# Modified: 2026-10-14 Asia/Shanghai - reproducible synthetic scaling data, no quality benchmark claim.
import csv, hashlib, json, random
from pathlib import Path

def main():
    root=Path(__file__).resolve().parent.parent/'data'
    manifest={}
    # Every size is a prefix of the same shuffled, independent Gaussian mixture.
    # Labels are for final evaluation only. This measures scalability, not SOTA quality.
    rng=random.Random(20261014)
    centers=[[-1.4]*4+[.7]*4,[.9]*4+[-1.1]*4,[.4,-.8,.4,-.8,.4,-.8,.4,-.8]]
    rows=[]
    for i in range(10000):
        label=rng.randrange(3)
        rows.append([rng.gauss(c,.45) for c in centers[label]]+[label])
    for n in (1000,5000,10000):
        p=root/f'synthetic_scaling_{n}_8d.csv'
        with p.open('x',encoding='utf-8',newline='') as f:
            csv.writer(f,lineterminator='\n').writerows(rows[:n])
        manifest[p.name]={'samples':n,'features':8,'clusters':3,'seed':20261014,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'kind':'synthetic Gaussian mixture for scalability'}
    p=root/'synthetic_scaling_manifest_20261014.json'
    with p.open('x',encoding='utf-8') as f:json.dump(manifest,f,indent=2)
    print(json.dumps(manifest,indent=2))

if __name__=='__main__':main()
