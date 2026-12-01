"""Local provenance and atomic file helpers for the restarted benchmark."""
import hashlib,json,os,tempfile,time
from pathlib import Path
import numpy as np
from contextlib import contextmanager

def _json_default(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,Path):return str(value)
    raise TypeError(type(value).__name__)

def read_json(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def atomic_replace(source,destination,retries=40):
    """Windows readers/indexers can briefly deny rename; keep the old file intact."""
    for attempt in range(retries):
        try:os.replace(source,destination);return
        except PermissionError:
            if attempt+1==retries:raise
            time.sleep(min(.2,.01*2**min(attempt,5)))

def canonical_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,default=_json_default,allow_nan=False).encode()).hexdigest()

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()

def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    handle,tmp=tempfile.mkstemp(prefix=path.name+'.',suffix='.tmp',dir=path.parent)
    try:
        with os.fdopen(handle,'w',encoding='utf8') as stream:json.dump(value,stream,ensure_ascii=False,indent=2,default=_json_default,allow_nan=False)
        atomic_replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

def source_hashes():
    root=Path(__file__).parent
    return {name:sha256(root/name) for name in ['runner.py','train_case.py','models.py','neurocore.py','readout_modes.py','controls.py','dataio.py','prepare_algae.py','prepare_fishing.py','metrics.py','common.py'] if (root/name).exists()}

def atomic_npz(path,**arrays):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    handle,tmp=tempfile.mkstemp(prefix=path.name+'.',suffix='.npz',dir=path.parent);os.close(handle)
    try:np.savez_compressed(tmp,**arrays);atomic_replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

def acquire_file_lock(path):
    """Nonblocking OS lock; closes/relinquishes automatically if a process dies."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    handle=path.open('a+b')
    if path.stat().st_size==0:handle.write(b'0');handle.flush()
    handle.seek(0)
    try:
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except OSError as exc:
        handle.close();raise RuntimeError(f'Another worker holds {path}') from exc
    return handle

@contextmanager
def file_lock(path):
    handle=acquire_file_lock(path)
    try:yield handle
    finally:handle.close()
