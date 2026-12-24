import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent
PYTHON = WORK / 'labram_ecog_pilot_20261118/runtime/bin/python'
COMPAT = WORK / 'inference_next_20261204/runtime/extracted/usr/lib/x86_64-linux-gnu'

def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')

def save(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    tmp.replace(path)

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def environment():
    env = os.environ.copy()
    env.update(LD_LIBRARY_PATH=str(COMPAT)+':'+env.get('LD_LIBRARY_PATH',''),
               PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='2',
               OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', HF_HUB_OFFLINE='1')
    env.pop('PYTHONPATH', None)
    return env

def snapshot():
    base=['nvidia-smi','--format=csv,noheader,nounits']
    raw=subprocess.check_output(base+['--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu'],env=environment(),text=True,timeout=20)
    apps=subprocess.check_output(base+['--query-compute-apps=gpu_uuid,pid,used_gpu_memory'],env=environment(),text=True,timeout=20)
    processes={}
    for row in csv.reader(apps.splitlines()):
        if len(row)==3:
            uuid,pid,mem=map(str.strip,row)
            processes.setdefault(uuid,[]).append(dict(pid=int(pid),memory_mib=mem))
    result=[]
    for row in csv.reader(raw.splitlines()):
        i,u,n,t,m,v=map(str.strip,row)
        result.append(dict(index=int(i),uuid=u,name=n,total_mib=int(t),used_mib=int(m),
                           utilization=int(v),processes=processes.get(u,[])))
    return result

def eligible(g):
    return ('A100' in g['name'] and g['total_mib']>=70000 and not g['processes']
            and g['used_mib']<=512 and g['utilization']<=5)

def claim():
    for g in snapshot():
        if not eligible(g): continue
        lock=(WORK/'ai_infra_projects'/(g['uuid']+'.lock')).open('a')
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            g=next(x for x in snapshot() if x['uuid']==g['uuid'])
            if eligible(g):return lock,g
        except BlockingIOError:pass
        except BaseException:
            lock.close();raise
        lock.close()
    return None,None

def verify():
    r=json.loads((ROOT/'source_receipt.json').read_text())
    for path,expected in r.items():
        if sha(path)!=expected:raise RuntimeError('Frozen file changed: '+path)
    for path,record in json.loads((ROOT/'input_receipt.json').read_text()).items():
        s=Path(path).stat()
        if s.st_size!=record['bytes'] or s.st_mtime_ns!=record['mtime_ns']:
            raise RuntimeError('Input changed: '+path)
    return r
