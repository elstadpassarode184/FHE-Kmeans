"""Check published summaries from archived observations. No encryption or training is launched."""
import argparse
import csv
import hashlib
import json
import math
import statistics as stats
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

def check(actual, expected, name):
    if not math.isclose(float(actual), float(expected), rel_tol=1e-10, abs_tol=1e-11):
        raise ValueError(f"{name}: calculated {actual}, recorded {expected}")

def ensure(ok, message):
    if not ok:
        raise ValueError(message)

@lru_cache(maxsize=None)
def clusters(run_id):
    rows = read(DATA / "runs" / run_id / "clusters.csv")
    return {int(r["SampleID"]): int(r["ClusterID"]) for r in rows}

@lru_cache(maxsize=None)
def coordinates(run_id):
    folder = DATA / "runs" / run_id
    for name, field in [("centroids_final.csv", "fhe_coordinate"), ("centroids.csv", "fhe"),
                        ("printed_centroids.csv", "fhe")]:
        if (folder / name).is_file():
            return {(int(r["cluster"]), int(r["feature"])): float(r[field]) for r in read(folder / name)}
    raise ValueError(f"Centroid file missing for {run_id}")

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, help="Optional JSON file for the recomputed totals.")
    options = ap.parse_args()
    runs = read(DATA / "formal_runs.csv")
    pairs = read(DATA / "pairs.csv")
    refs = read(DATA / "plaintext_references.csv")
    ids = {r["run_id"]: r for r in runs}
    ensure(len(ids) == len(runs) == 83, "Expected 83 unique encrypted runs.")
    ensure(Counter(r["backend"] for r in runs) == {"cpu": 9, "gpu": 74}, "Backend counts")
    ensure(Counter(r["phase"] for r in runs) == {"1":18, "2":48, "3":17}, "Phase counts")
    groups = defaultdict(list)
    for r in runs:
        folder = ROOT / r["record_dir"]
        record, = read(folder / "run_metrics.csv")
        launch = json.loads((folder / "launch.json").read_text(encoding="utf-8"))
        for key, column in [("train","training_seconds"),("app","total_seconds"),("plain_sse","plaintext_sse"),
                            ("fhe_sse","fhe_sse"),("N","samples"),("D","features"),("K","clusters")]:
            check(record[column], r[key], r["run_id"] + "/" + key)
        check(launch["wall_seconds"], r["wall"], "parent wall time")
        assignments = clusters(r["run_id"])
        ensure(len(assignments) == int(r["N"]), "Missing assignment")
        ensure(hashlib.sha256((folder/"clusters.csv").read_bytes()).hexdigest() == r["cluster_file_sha256"], "Assignment fingerprint")
        plain = {int(x["SampleID"]):int(x["ClusterID"]) for x in read(ROOT/r["plaintext_assignment_file"])}
        ensure(plain.keys() == assignments.keys(), "Sample index mismatch")
        check(sum(plain[k] == v for k,v in assignments.items()), r["matched"], "Reference agreement")
        groups[r["table"],r["dataset"],r["case"]].append(r)
    ensure(len(pairs) == 47, "Expected 47 comparisons.")
    for pair in pairs:
        left, right = pair["left"], pair["right"]
        a,b = clusters(left),clusters(right)
        ensure(a.keys()==b.keys(), "Pair sample indices")
        check(len(a),pair["samples"],"Paired samples")
        check(sum(v==b[k] for k,v in a.items()),pair["matched"],"Pair assignment agreement")
        x,y = coordinates(left),coordinates(right)
        ensure(x.keys()==y.keys(), "Pair centroid coordinates")
        check(max(abs(v-y[k]) for k,v in x.items()),pair["max_coordinate_delta"],"Pair centroid difference")
    for row in read(DATA/"timing_by_configuration.csv"):
        group = groups[row["table"],row["dataset"],row["case"]]
        check(len(group),row["n"],"Group size")
        for name in ("train","app","wall","rss_gib","vram_gib"):
            values = [float(r[name]) for r in group]
            check(stats.mean(values),row[name],"Group mean "+name)
            if len(values)>1:
                check(stats.stdev(values),row[name+"_sd"],"Sample SD "+name)
    ensure(len({r["run_id"] for r in refs})==len(refs)==72, "Expected 72 plaintext references.")
    ref_groups = defaultdict(list)
    for r in refs:
        metrics, = read(DATA/"plaintext"/(r["run_id"]+".csv"))
        for field in ("plaintext_sse","plaintext_acc_pct"):
            check(metrics[field],r[field],r["run_id"])
        ref_groups[r["dataset"],r["init"],r["seed"]].append(r)
    for summary in read(DATA/"plaintext_statistics.csv"):
        group = ref_groups[summary["dataset"],summary["init"],summary["seed"]]
        original, = [r for r in group if r["kind"]=="original"]
        shuffled = [r for r in group if r["kind"]=="permuted"]
        ensure(sorted(int(r["shuffle_seed"]) for r in shuffled)==[1,2,3,4,5],"Shuffle seeds")
        for field in ("plaintext_sse","plaintext_acc_pct"):
            values = [float(r[field]) for r in shuffled]
            for suffix,val in {"original":original[field],"mean":stats.mean(values),"sample_sd":stats.stdev(values),"min":min(values),"max":max(values)}.items():
                check(val,summary[field+"_"+suffix],"Table 17 "+field+" "+suffix)
    for fig in read(ROOT/"plots/data/backend.csv"):
        cpu=groups["9",fig["dataset"],"cpu"]
        gpu=groups["9",fig["dataset"],"gpu"]
        for field,col in [("train","train_ratio"),("wall","process_ratio")]:
            check(stats.mean(float(r[field]) for r in cpu)/stats.mean(float(r[field]) for r in gpu),fig[col],"Figure 5")
    for fig in read(ROOT/"plots/data/normalization.csv"):
        field={"training_seconds":"train","process_wall_seconds":"wall"}[fig["scope"]]
        if fig["type"]=="pair":
            a,b=(float(ids[fig[c]][field]) for c in ("legacy","joint"))
        else:
            a,b=(stats.mean(float(r[field]) for r in groups["13",fig["dataset"],case]) for case in ("legacy","joint"))
        check(a,fig["legacy_seconds"],"Figure 6 per-cluster normalization")
        check(b,fig["joint_seconds"],"Figure 6 joint normalization")
        check(100*(b/a-1),fig["change_pct"],"Figure 6 change")
    hist = json.loads((ROOT/"historical/table_s4_unrounded.json").read_text(encoding="utf-8"))
    for row in hist["computed"]:
        records=read(ROOT/"historical"/("training_"+row["dataset"]+".csv"))
        a,b=(stats.mean(float(r["process_wall_seconds"]) for r in records if r["requested"]==mode) for mode in (row["reference"],"auto"))
        check(a-b,row["unrounded_difference_s"],"Historical S4 difference")
        check(math.floor(float(row["outer_calibration_s"])/(a-b))+1,row["first_positive_run"],"Historical S4 break-even")
    result={"encrypted_runs":len(runs),"matched_pairs":len(pairs),"plaintext_references":len(refs),
            "fully_matching_runs":sum(int(r["matched"])==int(r["N"]) for r in runs),
            "matching_assignments":sum(int(r["matched"]) for r in runs),"sample_run_items":sum(int(r["N"]) for r in runs)}
    all_row, = [r for r in read(DATA/"agreement_by_phase.csv") if r["scope"]=="all"]
    for key,field in [("fully_matching_runs","fully_matching_runs"),("matching_assignments","matches"),("sample_run_items","sample_run_items")]:
        check(result[key],all_row[field],key)
    text=json.dumps(result,indent=2)
    if options.output: options.output.write_text(text+"\n",encoding="utf-8")
    print(text)

if __name__=="__main__":
    main()
