"""Fit and evaluate one frozen task/fold/model/seed, in separate phases.

Neural ``epochs`` are validation rounds. A continuous shuffled training stream
is consumed across rounds; capped rounds do not repeatedly discard their tail.
No test prediction or test score is computed in the fit phase.
"""
from __future__ import annotations
import argparse,math,os,platform,time
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from common import read_json,write_json,sha256,canonical_hash,source_hashes,atomic_npz,file_lock,atomic_replace

MODEL_MAP={'connectome':'wholebrain','rewired':'degree','matched_gru':'budget_gru','gru':'gru'}
GRAPH_MODELS={'connectome','rewired'}

class StopRequested(RuntimeError):
    exit_code=75

class TrainingStream:
    """Model-independent permutation per complete pass, resumable by cursor."""
    def __init__(self,indices,seed,cursor=0):
        self.indices=np.asarray(indices,dtype=np.int64)
        if self.indices.ndim!=1 or not len(self.indices) or len(np.unique(self.indices))!=len(self.indices):raise ValueError('Training pool must be nonempty and unique')
        self.seed=int(seed);self.cursor=int(cursor);self._pass=-1;self._order=None
        if self.cursor<0:raise ValueError('Negative stream cursor')
    def next(self,batch):
        if batch<1:raise ValueError('Positive batch size required')
        pass_id,offset=divmod(self.cursor,len(self.indices))
        if pass_id!=self._pass:
            rng=np.random.default_rng(np.random.SeedSequence([self.seed,pass_id,91000]))
            self._order=self.indices[rng.permutation(len(self.indices))];self._pass=pass_id
        count=min(int(batch),len(self.indices)-offset)
        result=self._order[offset:offset+count].copy();self.cursor+=count
        return result

def parameter_state(model):return {name:p.detach().cpu().clone() for name,p in model.named_parameters()}

def restore_parameters(model,state):
    own=dict(model.named_parameters())
    if set(own)!=set(state):raise ValueError('Checkpoint parameter schema mismatch')
    with torch.no_grad():
        for name,p in own.items():
            if p.shape!=state[name].shape:raise ValueError('Checkpoint parameter shape mismatch')
            p.copy_(state[name].to(p.device))

def atomic_torch(path,value):
    path=Path(path);temporary=path.with_name(path.name+f'.{os.getpid()}.tmp')
    try:torch.save(value,temporary);atomic_replace(temporary,path)
    finally:
        if temporary.exists():temporary.unlink()

def _device(cfg):
    device=str(cfg.get('device','cuda'))
    if device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('Configured CUDA device is unavailable')
    if device.startswith('cuda') and torch.cuda.mem_get_info()[0]/2**20<float(cfg.get('min_gpu_free_mib',0)):
        raise RuntimeError('Insufficient free GPU memory for the frozen configuration; do not change its batch automatically')
    return device

def _is_cuda(device):return str(device).startswith('cuda')

def _stop(root):return (Path(root)/'STOP_REQUEST').exists()

def _target(bundle,idx,task):
    if task=='fishing':return np.asarray(bundle['y'][idx],dtype=np.int64)
    return np.asarray(bundle['y_log'][idx]-bundle['ly_k0'][idx],dtype=np.float32)

def _build(name,bundle,cfg,seed):
    import models
    available=getattr(models,'MODEL_NAMES',())
    kind=name if name in available else MODEL_MAP[name]
    return models.build_model(kind,bundle['X'].shape[-1],4 if bundle['task']=='fishing' else 1,
        cfg['graph_path'],seed=seed,checkpoint_tokens=cfg.get('checkpoint_tokens',0),
        cache_dir=cfg.get('control_cache'),microsteps=cfg.get('microsteps',4),max_length=bundle['X'].shape[1])

def _loss(logits,target,task):
    return F.cross_entropy(logits,target.long(),reduction='sum') if task=='fishing' else F.mse_loss(logits[:,0],target.float(),reduction='sum')

def _eval_batch(name,cfg):return int(cfg.get('eval_graph_batch',64) if name in GRAPH_MODELS else cfg.get('eval_other_batch',512))

def validation_loss(model,bundle,idx,scaler,task,name,cfg,check_stop=None):
    from dataio import get_features
    model.eval();total=0.;count=0;batch=_eval_batch(name,cfg);device=cfg['device']
    with torch.inference_mode():
        for a in range(0,len(idx),batch):
            if check_stop:check_stop()
            sub=idx[a:a+batch];x=torch.from_numpy(get_features(bundle,sub,scaler)).to(device)
            target=torch.from_numpy(_target(bundle,sub,task)).to(device)
            value=_loss(model(x),target,task)
            if not torch.isfinite(value):raise FloatingPointError('Nonfinite validation loss')
            total+=float(value);count+=len(sub)
    if not count:raise ValueError('Empty validation split')
    return total/count

def _summary_features(bundle,idx,scaler,batch=512):
    from dataio import get_features
    result=[]
    for a in range(0,len(idx),batch):
        x=get_features(bundle,idx[a:a+batch],scaler)
        result.append(np.concatenate([x[:,-1],x.mean(1),x.std(1),x.min(1),x.max(1)],axis=1))
    return np.concatenate(result).astype(np.float32,copy=False)

def _tree_class_prob(model,features,threads):
    raw=model.predict_proba(features,thread_count=threads);prob=np.zeros((len(features),4),dtype=np.float64)
    classes=np.asarray(model.classes_,dtype=np.int64)
    if np.any((classes<0)|(classes>3)):raise ValueError('CatBoost class schema mismatch')
    prob[:,classes]=raw;return prob

def _make_identity(task,fold,name,seed,cfg,manifest):
    graph=cfg.get('graph_path');graph_hash=sha256(graph) if graph and Path(graph).is_file() else None
    return {'task':task,'fold':manifest.get('fold',str(fold)),'model':name,'seed':int(seed),
            'config':cfg,'config_sha256':canonical_hash(cfg),'source_hashes':source_hashes(),
            'fold_manifest_sha256':canonical_hash(manifest),'dataset_fingerprint':manifest['dataset_fingerprint'],
            'transformer_sha256':manifest['transformer_sha256'],'graph_sha256':graph_hash}

def _check_official_lock(task,fold,cfg,identity_hash,checkpoint_sha256=None):
    if task!='algae' or fold!='official_2026':return None
    path=cfg.get('phase_lock_path')
    if not path or not Path(path).is_file():raise PermissionError('Official 2026 evaluation requires the frozen all-fits phase lock')
    lock=read_json(path)
    if lock.get('status')!='frozen' or not lock.get('allow_official_2026'):raise PermissionError('Official 2026 phase lock is not released')
    if lock.get('config_sha256')!=canonical_hash(cfg) or lock.get('source_hashes')!=source_hashes():raise ValueError('Official 2026 phase lock source/config mismatch')
    allowed=lock.get('fit_identity_hashes')
    if allowed is not None and identity_hash not in allowed:raise PermissionError('This fitted case is not included in the official phase lock')
    checkpoints=lock.get('fit_checkpoints')
    if checkpoints is not None and checkpoints.get(identity_hash)!=checkpoint_sha256:raise ValueError('Official 2026 frozen checkpoint hash mismatch')
    return {'path':str(Path(path).resolve()),'sha256':sha256(path)}

def fit_neural(bundle,selected,scaler,task,name,seed,cfg,directory,identity_hash,root):
    device=_device(cfg);cfg={**cfg,'device':device};torch.set_num_threads(int(cfg.get('cpu_threads',4)))
    torch.manual_seed(seed);np.random.seed(seed)
    if _is_cuda(device):torch.cuda.manual_seed_all(seed)
    model,metadata=_build(name,bundle,cfg,seed);model.to(device);write_json(directory/'model_manifest.json',metadata)
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg.get('learning_rate',.001),weight_decay=cfg.get('weight_decay',.0001))
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=.5,patience=2,threshold=0.,threshold_mode='abs')
    train_idx=selected['train'];valid_idx=selected['valid'];stream=TrainingStream(train_idx,seed)
    state={'round_completed':0,'round_batches_done':0,'round_loss_sum':0.,'round_examples':0,'updates':0,'examples_seen':0,
           'best_loss':float('inf'),'best_round':0,'best_updates':0,'best_examples_seen':0,'bad_rounds':0,'train_seconds':0.,'validation_seconds':0.}
    latest=directory/'latest.pt';logpath=directory/'training.jsonl'
    if latest.exists():
        saved=torch.load(latest,map_location='cpu',weights_only=False)
        if saved['identity_hash']!=identity_hash:raise ValueError('Resume checkpoint identity mismatch')
        restore_parameters(model,saved['parameters']);optimizer.load_state_dict(saved['optimizer']);scheduler.load_state_dict(saved['scheduler'])
        # PyTorch load_state_dict casts moments to parameter devices while
        # retaining the CPU step counter required by non-capturable AdamW.
        state=saved['state'];state.setdefault('best_examples_seen',0);stream=TrainingStream(train_idx,seed,state['examples_seen'])
        torch.set_rng_state(saved['torch_rng'])
        if _is_cuda(device):torch.cuda.set_rng_state_all(saved['cuda_rng'])
    if logpath.exists():
        old=[read for read in logpath.read_text(encoding='utf8').splitlines() if read.strip()]
        import json
        keep=[line for line in old if json.loads(line)['epoch']<=state['round_completed']]
        logpath.write_text(''.join(line+'\n' for line in keep),encoding='utf8')
    if _is_cuda(device):torch.cuda.reset_peak_memory_stats()
    configured_maximum=int(cfg.get('max_epochs',40));minimum=int(cfg.get('min_epochs',5));patience=int(cfg.get('patience',8));batch=int(cfg.get('batch_size',1))
    cap=cfg.get('max_train_batches_per_epoch');round_batches=int(cap) if cap is not None else math.ceil(len(train_idx)/batch)
    if configured_maximum<1 or round_batches<1 or minimum<1 or patience<1 or batch<1:raise ValueError('Invalid training budget')
    ensure_full=bool(cfg.get('ensure_full_train_pass',False))
    maximum=max(configured_maximum,math.ceil(len(train_idx)/(batch*round_batches))) if ensure_full else configured_maximum
    def full_pass_gate():return not ensure_full or state['examples_seen']>=len(train_idx)
    def snapshot():
        return {'identity_hash':identity_hash,'parameters':parameter_state(model),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),
                'state':dict(state),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if _is_cuda(device) else []}
    def check_stop():
        if _stop(root):
            atomic_torch(latest,snapshot());write_json(directory/'progress.json',{'status':'paused',**state,'full_dataset_passes':state['examples_seen']/len(train_idx),'best_loss':state['best_loss'] if np.isfinite(state['best_loss']) else None})
            raise StopRequested('STOP_REQUEST saved neural optimizer/RNG/stream checkpoint')
    from dataio import get_features
    stop_reason='early_stopping' if full_pass_gate() and state['round_completed']>=minimum and state['bad_rounds']>=patience else 'update_budget_exhausted';fit_started=time.perf_counter()
    import json
    with logpath.open('a',encoding='utf8') as log:
        while state['round_completed']<maximum and stop_reason!='early_stopping':
            current=state['round_completed']+1
            while state['round_batches_done']<round_batches:
                check_stop();model.train();start=time.perf_counter();indices=stream.next(batch)
                x=torch.from_numpy(get_features(bundle,indices,scaler)).to(device);target=torch.from_numpy(_target(bundle,indices,task)).to(device)
                optimizer.zero_grad(set_to_none=True);loss=_loss(model(x),target,task)/len(indices)
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training loss')
                loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg.get('gradient_clip',1.))
                if not torch.isfinite(norm):raise FloatingPointError('Nonfinite gradient')
                optimizer.step()
                if _is_cuda(device):torch.cuda.synchronize()
                state['train_seconds']+=time.perf_counter()-start;state['updates']+=1;state['examples_seen']=stream.cursor
                state['round_batches_done']+=1;state['round_examples']+=len(indices);state['round_loss_sum']+=float(loss.detach())*len(indices)
                if state['updates']%int(cfg.get('save_every_updates',50))==0:atomic_torch(latest,snapshot())
                if state['updates']%25==0:write_json(directory/'progress.json',{'status':'training',**state,'best_loss':state['best_loss'] if np.isfinite(state['best_loss']) else None,'full_dataset_passes':stream.cursor/len(train_idx)})
            check_stop();start=time.perf_counter();val=validation_loss(model,bundle,valid_idx,scaler,task,name,cfg,check_stop)
            state['validation_seconds']+=time.perf_counter()-start
            # Before the first complete pass, retain the initial learning rate
            # and do not spend early-stopping patience on unseen train rows.
            gate=full_pass_gate()
            if gate:scheduler.step(val)
            state['round_completed']=current
            if gate and val<state['best_loss']:
                state['best_loss']=val;state['best_round']=current;state['best_updates']=state['updates'];state['best_examples_seen']=stream.cursor;state['bad_rounds']=0
                atomic_torch(directory/'best.pt',snapshot())
            elif gate:state['bad_rounds']+=1
            else:state['bad_rounds']=0
            event={'epoch':current,'validation_round':current,'epoch_definition':'fixed validation round, not necessarily a full dataset pass',
                   'train_loss':state['round_loss_sum']/state['round_examples'],'validation_loss':val,'learning_rate':optimizer.param_groups[0]['lr'],
                   'updates':state['updates'],'examples_seen':stream.cursor,'full_dataset_passes':stream.cursor/len(train_idx),
                   'ensure_full_train_pass':ensure_full,'full_train_pass_gate_open':gate,'max_rounds_effective':maximum,
                   'complete_training_passes':stream.cursor//len(train_idx),'train_seconds':state['train_seconds'],'validation_seconds':state['validation_seconds']}
            log.write(json.dumps(event)+'\n');log.flush()
            print('ROUND',task,name,seed,current,'val_loss',round(val,6),'updates',state['updates'],'passes',round(stream.cursor/len(train_idx),4),flush=True)
            state['round_batches_done']=0;state['round_loss_sum']=0.;state['round_examples']=0;atomic_torch(latest,snapshot())
            write_json(directory/'progress.json',{'status':'training',**state,'full_dataset_passes':stream.cursor/len(train_idx),'best_loss':state['best_loss'] if np.isfinite(state['best_loss']) else None})
            if gate and current>=minimum and state['bad_rounds']>=patience:stop_reason='early_stopping';break
    if not (directory/'best.pt').exists():raise RuntimeError('No selected checkpoint')
    return {'status':'fit_complete','identity_hash':identity_hash,'model':name,'trainable_parameters':sum(p.numel() for p in model.parameters()),
            'checkpoint':'best.pt','checkpoint_sha256':sha256(directory/'best.pt'),'epochs_completed':state['round_completed'],
            'validation_rounds_completed':state['round_completed'],'selected_round':state['best_round'],'selected_updates':state['best_updates'],
            'selected_examples_seen':state['best_examples_seen'],'selected_checkpoint_full_dataset_passes':state['best_examples_seen']/len(train_idx),
            'selected_checkpoint_saw_full_train_pool':state['best_examples_seen']>=len(train_idx),
            'best_validation_loss':state['best_loss'],'updates_completed':state['updates'],'examples_seen':stream.cursor,
            'unique_training_examples_seen':min(stream.cursor,len(train_idx)),'selected_training_pool_size':len(train_idx),
            'full_dataset_passes':stream.cursor/len(train_idx),'complete_training_passes':stream.cursor//len(train_idx),
            'max_rounds_configured':configured_maximum,'max_rounds_effective':maximum,'ensure_full_train_pass':ensure_full,
            'minimum_training_examples_before_early_stopping':len(train_idx) if ensure_full else 0,'full_training_pool_covered':stream.cursor>=len(train_idx),
            'train_seconds':state['train_seconds'],'validation_seconds':state['validation_seconds'],'fit_process_seconds_this_attempt':time.perf_counter()-fit_started,
            'stop_reason':stop_reason,'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30 if _is_cuda(device) else None,
            'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30 if _is_cuda(device) else None,
            'selection_criterion':'mean unweighted validation cross-entropy' if task=='fishing' else 'mean validation squared log-change error',
            'scheduler':'ReduceLROnPlateau(validation_loss), patience2 factor0.5 threshold0; no test score used',
            'epoch_definition':cfg.get('epoch_definition','validation round'), 'test_prediction_used':False}

def fit_catboost(bundle,selected,scaler,task,seed,cfg,directory,identity_hash,root):
    if _stop(root):raise StopRequested('STOP_REQUEST before CatBoost fitting')
    from catboost import CatBoostClassifier,CatBoostRegressor
    threads=int(cfg.get('cpu_threads',4));kwargs={'iterations':int(cfg.get('catboost_iterations',3000)),'depth':int(cfg.get('catboost_depth',6)),
       'learning_rate':float(cfg.get('catboost_learning_rate',.05)),'random_seed':seed,'thread_count':threads,'allow_writing_files':False,
       'loss_function':'MultiClass' if task=='fishing' else 'RMSE','verbose':False}
    model=CatBoostClassifier(**kwargs) if task=='fishing' else CatBoostRegressor(**kwargs)
    x=_summary_features(bundle,selected['train'],scaler);v=_summary_features(bundle,selected['valid'],scaler)
    y=_target(bundle,selected['train'],task);yv=_target(bundle,selected['valid'],task);start=time.perf_counter()
    write_json(directory/'progress.json',{'status':'catboost_fitting','train_examples':len(y),'valid_examples':len(yv),'max_iterations':kwargs['iterations']})
    print('CATBOOST FIT',task,seed,'train',len(y),'valid',len(yv),'max_trees',kwargs['iterations'],flush=True)
    model.fit(x,y,eval_set=(v,yv),use_best_model=True,early_stopping_rounds=int(cfg.get('catboost_early_stopping',100)),verbose=False)
    train_seconds=time.perf_counter()-start
    if task=='fishing':p=_tree_class_prob(model,v,threads);val=float(-np.log(np.clip(p[np.arange(len(yv)),yv],1e-15,1)).mean())
    else:val=float(np.mean((model.predict(v,thread_count=threads)-yv)**2))
    temporary=directory/'best.tmp.cbm';model.save_model(str(temporary));atomic_replace(temporary,directory/'best.cbm')
    write_json(directory/'model_manifest.json',{'model':'catboost','core':'CatBoostClassifier' if task=='fishing' else 'CatBoostRegressor','fit_parameters':kwargs,
       'input':'same fold-scaled sequences, summarized as last/mean/std/min/max per feature','summary_features':int(x.shape[1]),'early_stopping_uses':'validation only'})
    actual_iterations=len(model.get_evals_result().get('validation',{}).get('MultiClass' if task=='fishing' else 'RMSE',[]))
    print('CATBOOST FIT COMPLETE',task,seed,'best_iteration',model.get_best_iteration(),'validation_loss',val,flush=True)
    return {'status':'fit_complete','identity_hash':identity_hash,'model':'catboost','checkpoint':'best.cbm','checkpoint_sha256':sha256(directory/'best.cbm'),
       'trainable_parameters':None,'selected_iteration':int(model.get_best_iteration()),'tree_count':int(model.tree_count_),
       'best_validation_loss':val,'train_seconds':train_seconds,'validation_seconds':None,'examples_seen':len(y),'unique_training_examples_seen':len(y),
       'selected_training_pool_size':len(y),'updates_completed':None,'epochs_completed':None,'full_dataset_passes':None,
       'iterations_evaluated':actual_iterations,'stop_reason':'early_stopping' if actual_iterations<kwargs['iterations'] else 'tree_budget_exhausted',
       'test_prediction_used':False,'reference_not_equal_optimizer_budget':True}

def evaluate_case(bundle,selected,scaler,task,fold,name,seed,cfg,directory,identity_hash,root):
    from dataio import get_features
    from metrics import vessel_report,algae_metrics
    fit=read_json(directory/'fit_complete.json')
    if fit.get('identity_hash')!=identity_hash:raise ValueError('Fitted case identity mismatch')
    checkpoint=directory/fit['checkpoint']
    if sha256(checkpoint)!=fit['checkpoint_sha256']:raise ValueError('Selected checkpoint was modified')
    lock=_check_official_lock(task,fold,cfg,identity_hash,fit['checkpoint_sha256'])
    idx=np.asarray(selected['test'],dtype=np.int64);eval_identity=canonical_hash({'fit_identity_hash':identity_hash,'checkpoint_sha256':fit['checkpoint_sha256'],'test_indices':idx})
    predfile=directory/'predictions.npz';metricfile=directory/'metrics.json'
    if metricfile.exists():
        done=read_json(metricfile)
        if done.get('identity_hash')!=identity_hash or done.get('evaluation_identity_hash')!=eval_identity:raise ValueError('Completed evaluation identity mismatch')
        if not predfile.exists() or sha256(predfile)!=done['prediction_sha256']:raise ValueError('Completed prediction artifact was modified')
        print('SKIP EVALUATED',task,fold,name,seed,flush=True);return done
    begin=time.perf_counter();new_inference=False;evaluation_peak=None;previous_evaluation_seconds=0.
    progressfile=directory/'evaluation_progress.json'
    if predfile.exists():
        with np.load(predfile,allow_pickle=False) as z:
            if str(z['identity_hash'])!=identity_hash or str(z['evaluation_identity_hash'])!=eval_identity or not np.array_equal(z['idx'],idx):raise ValueError('Cached prediction identity/index mismatch')
            pred=z['pred']
        if progressfile.exists():previous_evaluation_seconds=float(read_json(progressfile).get('elapsed_seconds',0.))
    else:
        new_inference=True;progressfile=directory/'evaluation_progress.json';bufferfile=directory/'evaluation_buffer.npy';shape=(len(idx),4) if task=='fishing' else (len(idx),)
        if progressfile.exists():
            progress=read_json(progressfile)
            if progress.get('evaluation_identity_hash')!=eval_identity:raise ValueError('Partial evaluation identity mismatch')
            pred=np.lib.format.open_memmap(bufferfile,mode='r+');offset=int(progress['completed_rows'])
            previous_evaluation_seconds=float(progress.get('elapsed_seconds',0.))
            if pred.shape!=shape or not 0<=offset<=len(idx):raise ValueError('Partial prediction schema mismatch')
        else:
            pred=np.lib.format.open_memmap(bufferfile,mode='w+',shape=shape,dtype=np.float64);offset=0
            write_json(progressfile,{'evaluation_identity_hash':eval_identity,'completed_rows':0,'total_rows':len(idx),'elapsed_seconds':0.})
        torch.set_num_threads(int(cfg.get('cpu_threads',4)))
        if name=='catboost':
            from catboost import CatBoostClassifier,CatBoostRegressor
            model=CatBoostClassifier(thread_count=int(cfg.get('cpu_threads',4))) if task=='fishing' else CatBoostRegressor(thread_count=int(cfg.get('cpu_threads',4)))
            model.load_model(str(checkpoint));batch=int(cfg.get('eval_other_batch',512));device='cpu'
        else:
            device=_device(cfg);model,_=_build(name,bundle,cfg,seed);model.to(device)
            saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
            if saved['identity_hash']!=identity_hash:raise ValueError('Selected parameter checkpoint identity mismatch')
            restore_parameters(model,saved['parameters']);model.eval();batch=_eval_batch(name,cfg)
            if _is_cuda(device):torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            for a in range(offset,len(idx),batch):
                if _stop(root):
                    write_json(progressfile,{'evaluation_identity_hash':eval_identity,'completed_rows':a,'total_rows':len(idx),'elapsed_seconds':previous_evaluation_seconds+time.perf_counter()-begin})
                    raise StopRequested('STOP_REQUEST: partial evaluation cursor saved; completed predictions are reused')
                sub=idx[a:a+batch]
                if name=='catboost':
                    features=_summary_features(bundle,sub,scaler)
                    value=_tree_class_prob(model,features,int(cfg.get('cpu_threads',4))) if task=='fishing' else np.maximum(0,np.asarray(bundle['ly_k0'][sub])+model.predict(features,thread_count=int(cfg.get('cpu_threads',4))))
                else:
                    logits=model(torch.from_numpy(get_features(bundle,sub,scaler)).to(device))
                    value=logits.softmax(-1).cpu().numpy() if task=='fishing' else np.maximum(0,np.asarray(bundle['ly_k0'][sub],dtype=np.float64)+logits[:,0].cpu().numpy())
                if not np.isfinite(value).all():raise FloatingPointError('Nonfinite final prediction')
                pred[a:a+len(sub)]=value;pred.flush();write_json(progressfile,{'evaluation_identity_hash':eval_identity,'completed_rows':a+len(sub),'total_rows':len(idx),'elapsed_seconds':previous_evaluation_seconds+time.perf_counter()-begin})
        if name!='catboost' and _is_cuda(device):evaluation_peak=torch.cuda.max_memory_allocated()/2**30
        atomic_npz(predfile,idx=idx,pred=np.asarray(pred),identity_hash=np.array(identity_hash),evaluation_identity_hash=np.array(eval_identity),task=np.array(task),fold=np.array(fold),model=np.array(name),seed=np.array(seed))
    if task=='fishing':score=vessel_report(bundle['y'][idx],pred,bundle['group'][idx],n_rec=bundle['n_rec'][idx],day_id=bundle['sample_id'][idx]);primary='acc'
    else:score=algae_metrics(bundle['y_log'][idx],pred);primary='lRMSE'
    evaluation_seconds=time.perf_counter()-begin
    result={'status':'evaluated','task':task,'fold':fold,'model':name,'seed':seed,'identity_hash':identity_hash,'evaluation_identity_hash':eval_identity,
       'primary_name':primary,'primary_metric':score[primary],'test_metrics':score,'n_test':len(idx),'n_test_groups':len(np.unique(bundle['group'][idx])),
       'data_fingerprint':bundle.get('fingerprint'),'prediction_sha256':sha256(predfile),'fit':fit,'phase_lock':lock,
       'evaluation_seconds':previous_evaluation_seconds+evaluation_seconds,'evaluation_seconds_this_attempt':evaluation_seconds,'new_prediction_inference_this_attempt':new_inference,'evaluation_peak_allocated_gib':evaluation_peak,
       'trainable_parameters':fit.get('trainable_parameters'),'train_seconds':fit.get('train_seconds'),'validation_seconds':fit.get('validation_seconds'),
       'updates_completed':fit.get('updates_completed'),'examples_seen':fit.get('examples_seen'),'full_dataset_passes':fit.get('full_dataset_passes'),
       'selected_round':fit.get('selected_round'),'best_validation_loss':fit.get('best_validation_loss'),'peak_allocated_gib':fit.get('peak_allocated_gib'),
       'test_cache_policy':'Completed predictions are identity-checked and reused; interrupted partial inference resumes at its saved row cursor.',
       'prior_test_exposure':cfg.get('prior_test_exposure')}
    write_json(metricfile,result);print('EVALUATED',task,fold,name,seed,primary,result['primary_metric'],flush=True);return result

def _run_case(task,fold,name,seed,config,out,phase='fit',data_dir='data'):
    from dataio import make_fold
    cfg=read_json(config) if not isinstance(config,dict) else dict(config)
    if task not in ('fishing','algae') or name not in ('catboost','gru','matched_gru','connectome','rewired') or phase not in ('fit','evaluate'):raise ValueError('Unsupported task/model/phase')
    bundle,full,selected,scaler,manifest=make_fold(task,fold,data_dir,max_train_days=cfg.get('max_train_days',5),max_valid_days=cfg.get('max_valid_days',1),max_train_examples=cfg['max_train_examples'])
    bundle={**bundle,'task':task};fold=manifest.get('fold',str(fold));directory=Path(out)/task/fold/name/f'seed{seed}';directory.mkdir(parents=True,exist_ok=True)
    identity=_make_identity(task,fold,name,seed,cfg,manifest);identity_hash=canonical_hash(identity);manifestfile=directory/'manifest.json'
    if manifestfile.exists():
        if read_json(manifestfile).get('identity')!=identity:raise ValueError('Existing run source/config/data/scaler identity mismatch; use a new output folder')
    elif phase=='evaluate':raise FileNotFoundError('Evaluate requires an existing fitted run')
    else:
        write_json(manifestfile,{'identity':identity,'identity_hash':identity_hash,'environment':{'python':platform.python_version(),'numpy':np.__version__,'torch':torch.__version__,'torch_cuda':torch.version.cuda},'phase_policy':'fit reads train/valid only; evaluate after fit_complete and official phase lock',
            'training_stream':{'seed':seed,'permutation':'NumPy default_rng(SeedSequence([seed, complete_pass, 91000])).permutation(selected_train), continuous cursor; last partial batch kept',
                               'selected_training_pool_size':len(selected['train']),'selected_global_indices_sha256':canonical_hash(selected['train'])}})
        write_json(directory/'fold_manifest.json',manifest);write_json(directory/'transformer.json',scaler)
    fitfile=directory/'fit_complete.json'
    if phase=='evaluate':
        if not fitfile.exists():raise FileNotFoundError('Fit is incomplete; no test inference is permitted')
        return evaluate_case(bundle,selected,scaler,task,fold,name,seed,cfg,directory,identity_hash,out)
    if fitfile.exists():
        done=read_json(fitfile)
        if done.get('identity_hash')!=identity_hash:raise ValueError('Fit-complete identity mismatch')
        if sha256(directory/done['checkpoint'])!=done['checkpoint_sha256']:raise ValueError('Completed fitted checkpoint changed')
        print('SKIP FIT COMPLETE',task,fold,name,seed,flush=True);return done
    if name=='catboost':done=fit_catboost(bundle,selected,scaler,task,seed,cfg,directory,identity_hash,out)
    else:done=fit_neural(bundle,selected,scaler,task,name,seed,cfg,directory,identity_hash,out)
    done.update(task=task,fold=fold,seed=seed,dataset_fingerprint=manifest['dataset_fingerprint'],selected_counts=manifest['selected_counts'],full_split_counts=manifest['split_counts'])
    write_json(fitfile,done);return done

def run_case(task,fold,name,seed,config,out,phase='fit',data_dir='data'):
    """A case also owns an OS lock, protecting checkpoints after parent failure."""
    canonical=str(fold)
    if task=='fishing':
        for prefix in ('cv','fold'):
            if canonical.startswith(prefix):canonical=canonical[len(prefix):];break
        canonical='cv'+canonical
    elif canonical.isdigit():canonical='official_2026' if canonical=='2026' else 'rolling_'+canonical
    path=Path(out)/task/canonical/name/f'seed{seed}'/'.case.lock'
    with file_lock(path):return _run_case(task,fold,name,seed,config,out,phase,data_dir)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--task',required=True,choices=['fishing','algae']);p.add_argument('--fold',required=True);p.add_argument('--model',required=True,choices=['catboost','gru','matched_gru','connectome','rewired']);p.add_argument('--seed',type=int,default=0);p.add_argument('--config',default='configs/main.json');p.add_argument('--out',default='runs/reproduction');p.add_argument('--data-dir',default='data');p.add_argument('--phase',choices=['fit','evaluate'],default='fit');a=p.parse_args()
    try:run_case(a.task,a.fold,a.model,a.seed,a.config,a.out,a.phase,a.data_dir)
    except StopRequested as exc:print('PAUSED',str(exc),flush=True);raise SystemExit(75)
if __name__=='__main__':main()
