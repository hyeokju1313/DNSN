"""Read-only artifact and independently calculated point-score audit."""
import argparse,math,os,subprocess
from pathlib import Path
import numpy as np
from common import read_json,write_json,sha256,canonical_hash,source_hashes
from runner import cases,case_dir

def compare(a,b,label):
    if a is None or b is None:
        if a is not b:raise AssertionError(label+' undefined mismatch')
    elif not math.isclose(float(a),float(b),rel_tol=1e-9,abs_tol=1e-10):raise AssertionError(f'{label}: independent={a}, saved={b}')

def independent_fishing(y,pred,group,n_rec):
    ids,inv=np.unique(group,return_inverse=True);logs=np.zeros((len(ids),4),np.float64)
    np.add.at(logs,inv,np.log(np.asarray(pred,np.float64)+1e-9));pv=logs.argmax(1)
    truth=np.empty(len(ids),int)
    for i in range(len(ids)):
        labels=np.unique(y[inv==i])
        if len(labels)!=1:raise AssertionError('Vessel label conflict')
        truth[i]=labels[0]
    matrix=np.bincount(truth*4+pv,minlength=16).reshape(4,4);tp=matrix.diagonal().astype(float)
    denom=matrix.sum(0)+matrix.sum(1);f1=np.divide(2*tp,denom,out=np.zeros(4),where=denom>0)
    correct=truth==pv;records=np.bincount(inv,weights=n_rec)
    bins=np.digitize(records,[1,2,5,10,20,40,80,160,320,640],right=True)
    n=np.bincount(bins,minlength=11);success=np.bincount(bins,weights=correct,minlength=11)
    weights=np.array([17,10,9,6,4,7,15,8,5,11,8],float)/100.;ok=n>0
    ab=np.divide(success,n,out=np.zeros(11),where=ok);retained=weights[ok].sum()
    mock=float((weights[ok]*ab[ok]).sum()/retained)
    se=float(np.sqrt(np.sum(weights[ok]**2*ab[ok]*(1-ab[ok])/n[ok]))/retained)
    return {'acc':float(correct.mean()),'micro_f1':float(correct.mean()),'macro_f1':float(f1.mean()),'mock':mock,'mock_se':se,'n_vessels':len(ids)}

def independent_algae(y,p):
    if not np.isfinite(y).all() or not np.isfinite(p).all() or np.any(p<0):raise AssertionError('Invalid algae predictions')
    true=np.power(10.,np.asarray(y,np.float64))-1;guess=np.power(10.,np.asarray(p,np.float64))-1
    sst=float(np.square(true-true.mean()).sum());sse=float(np.square(true-guess).sum())
    corr=float(np.corrcoef(true,guess)[0,1]) if np.ptp(guess)>0 and np.ptp(true)>0 else 0.
    # Strict cells>10000 is mathematically log>log10(10001). Compare in
    # log space so an exactly equal boundary cannot round upward on inversion.
    boundary=np.log10(10001.);a=np.asarray(y)>boundary;b=np.asarray(p)>boundary;denom=int(a.sum()+b.sum())
    return {'lRMSE':float(np.sqrt(np.mean(np.square(y-p)))),'lMAE':float(np.abs(y-p).mean()),'NSE':1-sse/sst if sst>0 else None,'R2':max(corr,0.)**2,'F1':float(2*np.sum(a&b)/denom) if denom else 0.}

def audit(root,require_complete=False):
    from dataio import load_bundle,get_splits
    root=Path(root);protocol=read_json(root/'protocol.json');cfg=protocol['config'];plan=cases(cfg)+cases(cfg,True)
    errors=[];rows=[];missing=[];by_fold={};source_current=source_hashes()
    # Rehash actual files once, even if a stat-checked worker cache is present.
    old=os.environ.get('DATAIO_VERIFY_HASH');os.environ['DATAIO_VERIFY_HASH']='1'
    try:bundles={task:load_bundle(task) for task in cfg['tasks']}
    finally:
        if old is None:os.environ.pop('DATAIO_VERIFY_HASH',None)
        else:os.environ['DATAIO_VERIFY_HASH']=old
    if source_current!=protocol['active_source_hashes']:errors.append('Source differs from frozen main protocol')
    if sha256('METRICS_SOURCE.md')!=protocol['metrics_document_sha256']:errors.append('Metric specification document changed')
    current_graph_sha=sha256(cfg['graph_path'])
    for task,bundle in bundles.items():
        if bundle['fingerprint']!=protocol['datasets'][task]:errors.append(task+' actual data differs from frozen fingerprint')
    for case in plan:
        directory=case_dir(root,case);label='/'.join(str(case[k]) for k in ('task','fold','model','seed'))
        if not (directory/'metrics.json').exists():missing.append(label);continue
        try:
            m=read_json(directory/'metrics.json');manifest=read_json(directory/'manifest.json');fm=read_json(directory/'fold_manifest.json');fit=read_json(directory/'fit_complete.json');identity=manifest['identity']
            if any(identity[k]!=case[k] or m[k]!=case[k] for k in ('task','fold','model','seed')):raise AssertionError('Case folder/name identity mismatch')
            if identity['config']!=cfg or identity['source_hashes']!=protocol['active_source_hashes']:raise AssertionError('Run config/source mismatch')
            if identity.get('graph_sha256')!=current_graph_sha:raise AssertionError('Cases do not share the same unchanged graph file')
            if canonical_hash(identity)!=manifest['identity_hash'] or m['identity_hash']!=manifest['identity_hash']:raise AssertionError('Identity hash mismatch')
            if canonical_hash(fm)!=identity['fold_manifest_sha256']:raise AssertionError('Fold provenance changed')
            if canonical_hash(fm['transformer'])!=identity['transformer_sha256']:raise AssertionError('Scaler provenance changed')
            if sha256(directory/fit['checkpoint'])!=fit['checkpoint_sha256']:raise AssertionError('Selected checkpoint changed')
            if fit['selected_training_pool_size'] != fm['selected_counts']['train'] or not 0 < fit['selected_training_pool_size'] <= cfg['max_train_examples']:
                raise AssertionError('Training pool size differs from the 24-hour protocol')
            if case['model'] != 'catboost':
                budget = cfg['max_epochs'] * cfg['max_train_batches_per_epoch']
                if fit['updates_completed'] != budget or not fit['selected_checkpoint_saw_full_train_pool']:
                    raise AssertionError('Neural update budget or selected checkpoint coverage differs')
            predfile=directory/'predictions.npz'
            if sha256(predfile)!=m['prediction_sha256']:raise AssertionError('Prediction bytes changed')
            bundle=bundles[case['task']];expected=get_splits(bundle,case['task'])[case['fold']]['test']
            with np.load(predfile,allow_pickle=False) as z:idx=z['idx'];pred=z['pred'];saved_id=str(z['identity_hash'])
            if saved_id!=m['identity_hash'] or not np.array_equal(idx,expected):raise AssertionError('Prediction identity/test population mismatch')
            if len(idx)!=len(np.unique(idx)) or not np.isfinite(pred).all():raise AssertionError('Duplicate/nonfinite prediction rows')
            key=(case['task'],case['fold']);comparability=(fm['dataset_fingerprint'],fm['transformer_sha256'],canonical_hash(fm['selected_id_hashes']),canonical_hash(fm['split_id_hashes']))
            if key in by_fold and by_fold[key]!=comparability:raise AssertionError('Model/seed train/valid/scaler/test selection differs')
            by_fold[key]=comparability
            if case['task']=='fishing':
                if pred.shape!=(len(idx),4) or np.any(pred<0) or np.any(pred>1) or np.max(np.abs(pred.sum(1)-1))>1e-5:raise AssertionError('Invalid class probabilities')
                score=independent_fishing(bundle['y'][idx],pred,bundle['group'][idx],bundle['n_rec'][idx]);saved=m['test_metrics']
                for name in ('acc','micro_f1','macro_f1'):compare(score[name],saved[name],label+name)
                compare(score['mock'],saved['mock']['score'],label+'mock');compare(score['mock_se'],saved['mock']['se'],label+'mock_se')
            else:
                if pred.shape!=(len(idx),):raise AssertionError('Invalid regression shape')
                score=independent_algae(bundle['y_log'][idx],pred)
                for name,value in score.items():compare(value,m['test_metrics'][name],label+name)
                if case['fold']=='official_2026':
                    lock=read_json(cfg['phase_lock_path'])
                    if lock['config_sha256']!=canonical_hash(cfg) or lock['source_hashes']!=source_current or lock['protocol_sha256']!=canonical_hash(protocol):raise AssertionError('Official release protocol/source/config changed')
                    if m['phase_lock']['sha256']!=sha256(cfg['phase_lock_path']):raise AssertionError('Official phase lock changed after inference')
                    if lock['fit_checkpoints'].get(manifest['identity_hash'])!=fit['checkpoint_sha256']:raise AssertionError('2026 model absent from frozen release')
            row={**case,'point_scores':score,'n_test_rows':len(idx),'identity_hash':manifest['identity_hash']}
            if case['model'] in ('connectome','rewired'):
                mm=read_json(directory/'model_manifest.json')
                if (mm['graph_neurons'],mm['graph_edges'])!=(139255,15091983):raise AssertionError('Whole-brain scope changed')
                row['pool_sha256']=mm['fixed_readout']['weight_sha256']
            if case['model']=='matched_gru' and not read_json(directory/'model_manifest.json').get('budget_within_five_percent'):raise AssertionError('Trainable parameter budget exceeds tolerance')
            rows.append(row)
        except Exception as exc:errors.append(label+': '+repr(exc))
    for task in cfg['tasks']:
        fold_names=[c['fold'] for c in plan if c['task']==task]
        for fold in set(fold_names):
            for seed in cfg['seeds']:
                hashes={r['pool_sha256'] for r in rows if r['task']==task and r['fold']==fold and r['seed']==seed and 'pool_sha256'in r}
                if len(hashes)>1:errors.append(f'{task}/{fold}/seed{seed}: graph readout differs')
    result={'status':'failed' if errors else 'incomplete' if missing else 'pass','completed':len(rows),'expected':len(plan),'failures':errors,'missing':missing,'cases':rows,
       'method':'Independent point equations and complete-index provenance checks, no metric-module reuse','limits':['Cluster uncertainty and between-seed variability are reported separately.','Historical2026 test exposure remains; this is exploratory reevaluation.','OfficialTestA/B labels and verified weakTestB matching are unavailable.']}
    write_json(root/'report/final_audit.json',result)
    if result['status']=='pass':
        node='node'
        qa=subprocess.run([str(node),'qa-report.cjs',str(root/'report')],capture_output=True,text=True,encoding='utf8',creationflags=0x08000000 if os.name=='nt' else 0)
        result['browser_qa']={'pass':qa.returncode==0,'output':qa.stdout[-1000:],'error':qa.stderr[-2000:]}
        if qa.returncode:result['status']='failed';errors.append('Final report browser verification failed')
        write_json(root/'report/final_audit.json',result)
    print('RESULT AUDIT',result['status'],len(rows),'/',len(plan),flush=True)
    if errors or (require_complete and missing):raise RuntimeError('Result audit incomplete/failed; see report/final_audit.json')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',default='runs/reproduction');p.add_argument('--require-complete',action='store_true');a=p.parse_args();audit(a.run,a.require_complete)
