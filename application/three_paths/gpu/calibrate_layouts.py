# Modified: 2026-10-13 Asia/Shanghai - each layout is calibrated in a fresh process.
import argparse,csv,hashlib,json,os,re,subprocess,time
from pathlib import Path
from run_matrix import BINARY,GPU_DIR,ROOT,DATASETS,save_table
from compare_layouts import CLUSTERS

def main():
 p=argparse.ArgumentParser();p.add_argument('--dataset',choices=DATASETS,required=True);p.add_argument('--gpu-ids',required=True);p.add_argument('--batch-id',required=True);a=p.parse_args()
 if not re.fullmatch(r'[A-Za-z0-9_-]{1,40}',a.batch_id) or not re.fullmatch(r'\d+(,\d+)*',a.gpu_ids) or len(set(a.gpu_ids.split(',')))!=len(a.gpu_ids.split(',')):p.error('Invalid calibration identity/devices')
 out=ROOT/a.batch_id;out.mkdir(exist_ok=False,parents=True)
 env=os.environ.copy();env['HE_GPU_IDS']=a.gpu_ids;env.setdefault('OMP_NUM_THREADS','28')
 for name in ('HE_GPU_ID','HE_STOP_AFTER_GPU_SELECTION','HE_STOP_AFTER_KEY_LOAD'):env.pop(name,None)
 attempts=[]
 def run(tag,scope,mode='legacy',group=0,profile=None):
  rid=a.batch_id+'_'+tag;cmd=[str(BINARY),'--dataset',a.dataset,'--run-id',rid,'--normalization',mode,'--calibrate-layout',str(scope)]
  if group:cmd+=['--group-size',str(group)]
  if profile:cmd+=['--layout-profile',str(profile)]
  start=time.monotonic();print('CALIBRATE',rid,flush=True)
  with (out/(rid+'.log')).open('w') as log:
   try:code=subprocess.run(cmd,cwd=GPU_DIR,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1800).returncode
   except subprocess.TimeoutExpired:code=124
  attempts.append(dict(run_id=rid,mode=mode,group_size=group,scope=scope,exit_code=code,process_wall_seconds=time.monotonic()-start))
  save_table(out/'attempts.csv',list(attempts[0]),attempts)
  if code:raise RuntimeError('Calibration failed; evidence retained, no automatic retry')
  return ROOT/rid/'layout_profile.csv'
 prices=run('prices',3)
 with prices.open(newline='') as f:price_rows=list(csv.DictReader(f))
 assert len(price_rows)==24 and all(x['schema']=='level-v1' for x in price_rows)
 fingerprint=price_rows[0]['fingerprint'];assert all(x['fingerprint']==fingerprint for x in price_rows)
 merged=[dict(x,schema='pipeline-v5') for x in price_rows]
 variants=[('legacy',0),('joint',0)]+[('grouped',g) for g in range(1,CLUSTERS[a.dataset])]
 for mode,group in variants:
  tag=mode+('_g'+str(group) if group else '')
  part=run(tag,2,mode,group,prices)
  with part.open(newline='') as f:rows=list(csv.DictReader(f))
  full=[x for x in rows if x['op'].startswith('pipeline_')]
  assert len(rows)==25 and len(full)==1 and full[0]['op']=='pipeline_'+tag
  assert all(x['schema']=='pipeline-v5' and x['fingerprint']==fingerprint for x in rows)
  assert [dict(x,schema='pipeline-v5') for x in price_rows]==rows[:24]
  merged+=full
 # C++ profile rows use LF; csv's default Excel dialect writes CRLF even on
 # Linux. Keep a compatible byte format rather than changing measured prices.
 with (out/'layout_profile.csv').open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(merged[0]),lineterminator='\n')
  writer.writeheader();writer.writerows(merged);f.flush();os.fsync(f.fileno())
 (out/'complete.json').write_text(json.dumps(dict(schema='pipeline-v5',fresh_process_per_layout=True,public_inputs_only=True,measurements_per_layout=5,profile_sha256=hashlib.sha256((out/'layout_profile.csv').read_bytes()).hexdigest(),total_process_wall_seconds=sum(x['process_wall_seconds'] for x in attempts)),indent=2))
 print('COMPLETE fresh-process calibration',out,flush=True)
if __name__=='__main__':main()
