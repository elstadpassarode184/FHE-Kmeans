# Modified: 2026-10-13 Asia/Shanghai - independent initializations and repeated layout validation.
import argparse
import csv
import math
import os
from pathlib import Path
import re
import subprocess
import time
from run_matrix import BINARY,DATASETS,GPU_DIR,ROOT,save_table,validate
from compare_normalization import compare_pair

CLUSTERS={'iris':3,'wine':3,'breast_cancer':2,'twodiamonds':2}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--datasets',nargs='+',choices=DATASETS,required=True)
    p.add_argument('--gpu-ids',required=True)
    p.add_argument('--profile',type=Path,required=True)
    p.add_argument('--batch-id',required=True)
    p.add_argument('--repeats',type=int,default=1)
    p.add_argument('--init',choices=('uniform','first_k','random','kmeans++'),default='uniform')
    p.add_argument('--seed',type=int,default=0)
    a=p.parse_args()
    if a.repeats<1 or a.seed<0 or not re.fullmatch(r'[A-Za-z0-9_-]{1,40}',a.batch_id) or not re.fullmatch(r'\d+(,\d+)*',a.gpu_ids):
        p.error('Invalid public experiment configuration')
    if len(set(a.gpu_ids.split(',')))!=len(a.gpu_ids.split(',')) or not a.profile.is_file():
        p.error('Missing profile or repeated GPU IDs')
    out=ROOT/a.batch_id;out.mkdir(parents=True,exist_ok=False)
    env=os.environ.copy()
    for key in ('HE_GPU_ID','HE_STOP_AFTER_GPU_SELECTION','HE_STOP_AFTER_KEY_LOAD'):
        env.pop(key,None)
    env['HE_GPU_IDS']=a.gpu_ids
    attempts=[];records=[];comparisons=[];selection=[]
    for index,dataset in enumerate(dict.fromkeys(a.datasets)):
        for repetition in range(1,a.repeats+1):
            variants=[('legacy',0),('joint',0)]+[('grouped',g) for g in range(1,CLUSTERS[dataset])]+[('auto',0)]
            offset=(index+repetition-1)%len(variants)
            variants=variants[offset:]+variants[:offset]
            rows={};directories={};run_ids={}
            for mode,g in variants:
                key=mode+('_g'+str(g) if g else '')
                run_id='{}_{}_r{}_{}'.format(a.batch_id,dataset,repetition,key)
                directory=ROOT/run_id;cmd=[str(BINARY),'--dataset',dataset,'--init',a.init,'--seed',str(a.seed),
                    '--run-id',run_id,'--normalization',mode,'--layout-profile',str(a.profile.resolve())]
                if g:cmd+=['--group-size',str(g)]
                print('RUN '+run_id,flush=True)
                started=time.monotonic()
                with (out/(run_id+'_console.log')).open('w') as log:
                    try:code=subprocess.run(cmd,cwd=GPU_DIR,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1800).returncode
                    except subprocess.TimeoutExpired:code=124
                attempt=dict(run_id=run_id,dataset=dataset,repetition=repetition,requested=key,
                             exit_code=code,process_wall_seconds=time.monotonic()-started)
                attempts.append(attempt);save_table(out/'attempts.csv',list(attempt),attempts)
                if code:raise RuntimeError(run_id+' failed; logs retained, no retry or silent fallback.')
                row=validate(directory,(dataset,a.init,a.seed),mode)
                if not math.isfinite(float(row['centroid_update_seconds'])):
                    raise RuntimeError('Non-finite centroid stage time')
                rows[key]=row;directories[key]=directory;run_ids[key]=run_id
                item=dict(dataset=dataset,repetition=repetition,requested=key,selected=row['normalization'],
                          group_size=row['group_size'],run_id=run_id,training_seconds=row['training_seconds'],
                          centroid_update_seconds=row['centroid_update_seconds'],
                          predicted_centroid_seconds_per_round=row['predicted_centroid_seconds_per_round'],
                          process_wall_seconds=attempt['process_wall_seconds'],
                          sampled_peak_mib=row['process_vram_peak_sampled_mib'])
                records.append(item);save_table(out/'records.csv',list(item),records)
            for key in rows:
                if key=='legacy':continue
                delta,agreement=compare_pair(directories['legacy'],directories[key],rows['legacy'],rows[key],0.005,0.99)
                item=dict(dataset=dataset,repetition=repetition,variant=key,baseline_run=run_ids['legacy'],
                          variant_run=run_ids[key],centroid_max_abs_difference=delta,assignment_agreement=agreement)
                comparisons.append(item);save_table(out/'comparisons.csv',list(item),comparisons)
            forced={key:float(row['centroid_update_seconds']) for key,row in rows.items() if key!='auto'}
            best=min(forced,key=forced.get)
            chosen=rows['auto']['normalization']
            chosen_key=chosen+('_g'+rows['auto']['group_size'] if chosen=='grouped' else '')
            actual=float(rows['auto']['centroid_update_seconds'])
            # Both metrics are shown: estimated choice regret using the forced
            # run, and an independently rerun auto result affected by run noise.
            item=dict(dataset=dataset,repetition=repetition,selected=chosen_key,
                      best_forced_layout=best,best_forced_centroid_seconds=forced[best],
                      chosen_forced_centroid_seconds=forced[chosen_key],auto_centroid_seconds=actual,
                      choice_regret_pct=100*(forced[chosen_key]/forced[best]-1),
                      auto_run_regret_pct=100*(actual/forced[best]-1),
                      predicted_auto_centroid_seconds=5*float(rows['auto']['predicted_centroid_seconds_per_round']))
            selection.append(item);save_table(out/'selection.csv',list(item),selection)
    print('COMPLETE {} runs: {}'.format(len(attempts),out),flush=True)

if __name__=='__main__':main()
