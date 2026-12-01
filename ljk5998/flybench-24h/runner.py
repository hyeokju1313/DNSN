"""Restartable, single-worker benchmark including a once-only 2026 release gate.

Long nonlinear jobs continue independently of the chat. Each job is a separate
process, releasing GPU buffers at exit. No other user's process is stopped.
"""
from __future__ import annotations
import argparse,datetime,html,itertools,os,subprocess,sys,time,traceback
from pathlib import Path
from common import read_json,write_json,canonical_hash,sha256,source_hashes,acquire_file_lock,atomic_replace

FISH_FOLDS=[f'cv{i}' for i in range(5)]
ALGAE_FOLDS=[f'rolling_{i}' for i in range(2019,2026)]
TZ=datetime.timezone(datetime.timedelta(hours=9))
NOW=lambda:datetime.datetime.now(TZ).isoformat(timespec='seconds')
NO_WINDOW=0x08000000 if os.name=='nt' else 0
BELOW_NORMAL=0x00004000 if os.name=='nt' else 0
_LOCK_HANDLES=[]

def cases(cfg,official=False):
    result=[]
    for task in cfg['tasks']:
        folds=['official_2026'] if official and task=='algae' else ([] if official else FISH_FOLDS if task=='fishing' else ALGAE_FOLDS)
        for fold,model,seed in itertools.product(folds,cfg['models'],cfg['seeds']):
            result.append({'task':task,'fold':fold,'model':model,'seed':int(seed)})
    # Observe the longer sequence and graph timings early, under the frozen budget.
    first = [('algae', 'rolling_2019', 'gru', 0), ('algae', 'rolling_2019', 'rewired', 0),
             ('fishing', 'cv0', 'connectome', 0)]
    def priority(case):
        key = tuple(case[name] for name in ('task', 'fold', 'model', 'seed'))
        rank = first.index(key) if key in first else len(first)
        return (rank, case['model'] != 'catboost', cfg['tasks'].index(case['task']),
                case['fold'], cfg['models'].index(case['model']), case['seed'])
    return sorted(result, key=priority)

def case_dir(root,case):return Path(root)/case['task']/case['fold']/case['model']/f"seed{case['seed']}"

def read_safe(path,default=None):
    try:return read_json(path)
    except (FileNotFoundError,ValueError,OSError):return default

def state_summary(root,planned):
    fitted=sum((case_dir(root,c)/'fit_complete.json').is_file() for c in planned)
    evaluated=sum((case_dir(root,c)/'metrics.json').is_file() for c in planned)
    return {'planned':len(planned),'fitted':fitted,'evaluated':evaluated}

def update_status(root,planned,status,active=None,detail=None):
    root=Path(root);progress={}
    if active:
        directory=case_dir(root,active['case'])
        progress=read_safe(directory/'evaluation_progress.json' if active['phase']=='evaluate' else directory/'progress.json',{})
    obj={'updated_at':NOW(),'supervisor_pid':os.getpid(),'status':status,**state_summary(root,planned),'active':active,'progress':progress,'detail':detail,
         'notes':['Three independent seeds; dataset/fold/model identities are frozen.','24h target: up to 800 training rows per split and 1000 neural updates; all test rows.','Official2026 prediction release requires every official fit to finish.']}
    write_json(root/'status.json',obj)
    def esc(x):return html.escape(str(x))
    rows=''.join('<tr><td>'+esc(c['task'])+'</td><td>'+esc(c['fold'])+'</td><td>'+esc(c['model'])+'</td><td>'+esc(c['seed'])+'</td><td>'+('평가 완료' if (case_dir(root,c)/'metrics.json').exists() else '학습 완료' if (case_dir(root,c)/'fit_complete.json').exists() else '대기')+'</td></tr>' for c in planned)
    link='<a href="report/index.html">현재 결과 보고서</a>' if (root/'report/index.html').exists() else '최종 결과 보고서는 완료 후 생성됩니다.'
    content=f'''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="refresh" content="30"><title>24시간 예산 벤치마크 진행</title><style>body{{font:16px/1.7 "Malgun Gothic",sans-serif;max-width:1100px;margin:auto;padding:24px;background:#f4f6f3;color:#173c34}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:white;padding:15px}}table{{border-collapse:collapse;width:100%;font-size:13px;background:white}}td,th{{padding:7px;border:1px solid #d5dfd7;text-align:left}}.table{{overflow:auto}}a{{color:#176b61}}</style><h1>METRICS 기준 24시간 예산 벤치마크</h1><p>상태: <b>{esc(status)}</b> · 학습 {obj['fitted']}/{obj['planned']} · 최종 평가 {obj['evaluated']}/{obj['planned']} · {esc(obj['updated_at'])}</p><p>분할마다 학습 표본 최대 800개, 신경망 업데이트 1,000회, 시험 표본 전체를 사용합니다. 이 페이지는 30초마다 새로고침합니다. 완료하지 않은 점수는 표시하지 않습니다.</p><p>{link} · <a href="status.json">상태 JSON</a> · <a href="protocol.json">동결 프로토콜</a></p><h2>현재 작업</h2><pre>{esc(__import__('json').dumps({'active':active,'progress':progress,'detail':detail},ensure_ascii=False,indent=2))}</pre><div class="table"><table><tr><th>자료</th><th>분할</th><th>모델</th><th>seed</th><th>상태</th></tr>{rows}</table></div></html>'''
    temp=root/'progress.tmp.html';temp.write_text(content,encoding='utf8');atomic_replace(temp,root/'progress.html')
    return obj

def check_sources(protocol):
    if protocol['active_source_hashes']!=source_hashes():raise RuntimeError('Active sources changed after protocol freeze; use a new run folder')

def check_stop(root):return (Path(root)/'STOP_REQUEST').exists()

def gpu_free_mib():
    try:
        result=subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,creationflags=NO_WINDOW,timeout=15)
        return float(result.stdout.strip().splitlines()[0]) if result.returncode==0 else None
    except (OSError,ValueError,subprocess.TimeoutExpired,IndexError):return None

def wait_gpu(cfg,root,planned,active):
    required=float(cfg.get('min_gpu_free_mib',1800))
    while True:
        if check_stop(root):return False
        free=gpu_free_mib()
        if free is None or free>=required:return True
        update_status(root,planned,'waiting_for_gpu_memory',active,{'available_mib':free,'required_mib':required,'policy':'No other process is stopped; frozen training batch is preserved.'})
        time.sleep(15)

def invoke_case(case,phase,cfg,config_path,root,planned,protocol):
    check_sources(protocol)
    active={'case':case,'phase':phase};directory=case_dir(root,case)
    if check_stop(root):
        update_status(root,planned,'stopped_by_request');return 75
    if case['model']!='catboost' and cfg['device'].startswith('cuda'):
        if not wait_gpu(cfg,root,planned,active):
            update_status(root,planned,'stopped_by_request');return 75
    cmd=[sys.executable,'train_case.py','--task',case['task'],'--fold',case['fold'],'--model',case['model'],'--seed',str(case['seed']),'--phase',phase,'--config',str(config_path),'--out',str(root)]
    logdir=root/'logs';logdir.mkdir(parents=True,exist_ok=True)
    log=logdir/f"{case['task']}-{case['fold']}-{case['model']}-seed{case['seed']}-{phase}.log"
    with log.open('a',encoding='utf8') as stream:
        stream.write('\n'+NOW()+' '+repr(cmd)+'\n');stream.flush()
        child=subprocess.Popen(cmd,stdout=stream,stderr=subprocess.STDOUT,creationflags=NO_WINDOW|BELOW_NORMAL)
        active['worker_pid']=child.pid;write_json(root/'active_worker.json',active)
        update_status(root,planned,'running',active)
        last=0.
        try:
            while child.poll() is None:
                if time.monotonic()-last>15:
                    update_status(root,planned,'stop_requested' if check_stop(root) else 'running',active);last=time.monotonic()
                time.sleep(2)
        except KeyboardInterrupt:
            (root/'STOP_REQUEST').write_text(NOW()+' keyboard interruption',encoding='utf8')
            update_status(root,planned,'stop_requested',active)
            try:child.wait(timeout=120)
            except subprocess.TimeoutExpired:child.terminate();child.wait()
            update_status(root,planned,'stopped_by_request');return 75
    if child.returncode not in (0,75):
        tail='\n'.join(log.read_text(encoding='utf8',errors='replace').splitlines()[-30:])
        raise RuntimeError(f'Worker exited {child.returncode}: {case} {phase}\n{tail}')
    update_status(root,planned,'stopped_by_request' if child.returncode==75 else 'running',None)
    return child.returncode

def release_official(root,cfg,official,protocol):
    """Freeze all 15 selected official checkpoints before any official inference."""
    check_sources(protocol);fits=[];checkpoints={}
    for case in official:
        directory=case_dir(root,case);fit=read_json(directory/'fit_complete.json');manifest=read_json(directory/'manifest.json')
        if fit['identity_hash']!=manifest['identity_hash']:raise ValueError('Official fit identity does not match its manifest')
        if manifest['identity']['config_sha256']!=canonical_hash(cfg) or manifest['identity']['source_hashes']!=source_hashes():raise ValueError('Official fit config/source mismatch')
        actual=sha256(directory/fit['checkpoint'])
        if actual!=fit['checkpoint_sha256']:raise ValueError('Official checkpoint changed before release')
        fits.append(fit['identity_hash']);checkpoints[fit['identity_hash']]=actual
    lock={'status':'frozen','allow_official_2026':True,'config_sha256':canonical_hash(cfg),'source_hashes':source_hashes(),'fit_identity_hashes':sorted(fits),'fit_checkpoints':checkpoints,'official_cases':official,'run_root':str(root.resolve()),'protocol_sha256':canonical_hash(protocol)}
    path=Path(cfg['phase_lock_path'])
    if path.resolve()!=(root/'official_2026_lock.json').resolve():raise ValueError('phase_lock_path must belong to the selected output folder')
    if path.exists():
        if read_json(path)!=lock:raise ValueError('Official release was already frozen with different fitted weights/settings')
    else:write_json(path,lock)
    return lock

def refresh_report(root,cfg):
    args=[sys.executable,'report.py','--run',str(root),'--out',str(root/'report'),'--bootstrap-repeats',str(cfg.get('bootstrap_repeats',5000))]
    with (root/'logs/report.log').open('a',encoding='utf8') as log:
        result=subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,creationflags=NO_WINDOW|BELOW_NORMAL)
    if result.returncode:raise RuntimeError('Report failed; see logs/report.log (trained results are preserved)')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',default='configs/main.json');p.add_argument('--out',default='runs/reproduction');p.add_argument('--resume',action='store_true');p.add_argument('--preflight-only',action='store_true');a=p.parse_args()
    cfg=read_json(a.config);root=Path(a.out);root.mkdir(parents=True,exist_ok=True);(root/'logs').mkdir(exist_ok=True)
    _LOCK_HANDLES.append(acquire_file_lock(root/'supervisor.lock'))
    planned=cases(cfg)+cases(cfg,True)
    if len(planned)!=195:raise ValueError('Main plan requires 5 models ×3 seeds ×(5 vessel folds +8 algae folds)=195 fits')
    if a.resume and check_stop(root):(root/'STOP_REQUEST').unlink()
    from dataio import load_bundle
    data={task:load_bundle(task)['fingerprint'] for task in cfg['tasks']}
    protocol={'config':cfg,'config_sha256':canonical_hash(cfg),'active_source_hashes':source_hashes(),'metrics_document_sha256':sha256('METRICS_SOURCE.md'),'datasets':data,'planned':planned,
       'model_definition':'Existing nonlinear full-neuron shared-parameter rate model; not a precompiled linear filter.','seeds':cfg['seeds'],'selection':'Validation loss only; all model/fold settings fixed before predictions.',
       'fishing_split':'Fresh disjoint vessel5fold; test all399025days, mean log probability vessel aggregation; version1027, external1103v2 mock weights.',
       'test_b':'Not evaluated; verified matching/hourly model absent. Metric functions are implemented and tested.',
       'past_exposure':cfg['prior_test_exposure']}
    path=root/'protocol.json'
    if path.exists():
        if read_json(path)!=protocol:raise ValueError('Frozen protocol/data/source mismatch; use a new run folder')
    else:write_json(path,protocol)
    update_status(root,planned,'preflight_complete')
    if a.preflight_only:return
    try:
        # CV and historical tests can produce progress results; settings never
        # adapt to their test metrics. The official2026 gate remains shut.
        for case in cases(cfg):
            if invoke_case(case,'fit',cfg,a.config,root,planned,protocol)==75:return
            if invoke_case(case,'evaluate',cfg,a.config,root,planned,protocol)==75:return
            if state_summary(root,planned)['evaluated']%15==0:refresh_report(root,cfg)
        official=cases(cfg,True)
        for case in official:
            if invoke_case(case,'fit',cfg,a.config,root,planned,protocol)==75:return
        release_official(root,cfg,official,protocol)
        for case in official:
            if invoke_case(case,'evaluate',cfg,a.config,root,planned,protocol)==75:return
        refresh_report(root,cfg)
        audit=subprocess.run([sys.executable,'verify_results.py','--run',str(root),'--require-complete'],creationflags=NO_WINDOW|BELOW_NORMAL)
        if audit.returncode:raise RuntimeError('Completed result audit failed; see report/final_audit.json')
        update_status(root,planned,'complete',None,{'report':str(root/'report/index.html'),'validation':'final audit passed'})
    except BaseException as exc:
        update_status(root,planned,'failed',None,{'error':repr(exc),'traceback':traceback.format_exc()})
        raise

if __name__=='__main__':main()
