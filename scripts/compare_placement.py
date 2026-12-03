"""Run paired placement trials, freeze a development baseline, then test on a fresh cohort."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

import numpy as np

from placement import ADAPTIVE, LONG, PACKED, SHORT

MODES = ("sequential", "two-client", "bursty-1", "bursty-2.5")
FIXED = ("gpu", SHORT, LONG, PACKED, ADAPTIVE, "8-short-fixed-raw", "10-short-fixed-raw")
HERE = Path(__file__).resolve().parent


def read_trial(path, expected):
    with path.open() as f:
        rows = [json.loads(line) for line in f]
    if len(rows) != expected + 1 or not rows[-1].get("summary") or rows[-1]["n"] != expected:
        raise ValueError(f"Incomplete trial: {path}")
    summary = rows.pop()
    if len({r["qid"] for r in rows}) != expected:
        raise ValueError(f"Repeated question: {path}")
    return rows, summary


def summarize(rows, summary):
    def avg(key):
        return statistics.mean(r[key] for r in rows)
    return dict(n=len(rows), p50_ms=np.median([r["e2e_ms"] for r in rows]),
                p95_ms=np.quantile([r["e2e_ms"] for r in rows], .95), qps=summary["qps"],
                recall=avg("recall_top"), f1=avg("f1"), em=avg("em"),
                peak_rss_gib=summary["peak_rss_gb"], rerank_load_s=summary["load_s"]["S2"],
                selection_ns=summary["selection_ns"], actual=summary["chosen_strategy"])


def freeze_fixed(dev):
    # Equal workload weights; take the mean of relative p95 within matched rounds.
    by_key = {(r["mode"], r["seed"], r["strategy"]): r for r in dev}
    board = {}
    for tag in FIXED:
        ratios, recall_deltas, f1_deltas = [], [], []
        for mode in MODES:
            per_mode = []
            for seed in (1, 2):
                row = by_key[mode, seed, tag]
                base = by_key[mode, seed, "gpu"]
                ratios.append(row["p95_ms"] / base["p95_ms"])
                per_mode.append((row["recall"]-base["recall"], row["f1"]-base["f1"]))
            recall_deltas.append(statistics.mean(x for x, y in per_mode))
            f1_deltas.append(statistics.mean(y for x, y in per_mode))
        board[tag] = dict(relative_p95=statistics.mean(ratios), worst_recall_delta=min(recall_deltas),
                          worst_f1_delta=min(f1_deltas),
                          eligible=min(recall_deltas)>=-.010000001 and min(f1_deltas)>=-.020000001)
    winner = min((k for k in board if board[k]["eligible"]), key=lambda k: board[k]["relative_p95"])
    return dict(winner=winner, candidates=board)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cohort", type=Path, required=True)
    p.add_argument("--until", type=datetime.fromisoformat, required=True, help="ISO deadline with UTC offset")
    a = p.parse_args()
    if a.until.tzinfo is None:
        p.error("--until requires a timezone offset")
    root = a.out.resolve()
    for sub in ("raw", "logs"):
        (root/sub).mkdir(parents=True, exist_ok=True)
    trials = []

    def trial(split, mode, tag, seed):
        n = 60 if split == "dev" else 100
        name = f"{split}-{mode}-{tag}-r{seed}"
        path = root/"raw"/(name+".jsonl")
        if not path.exists():
            seconds = a.until.timestamp()-time.time()
            if seconds < 60 or shutil.disk_usage(root).free < 500*2**20:
                raise RuntimeError("Time or disk budget exhausted")
            print(datetime.now().isoformat(timespec="seconds"), "START", name, flush=True)
            scenario = "bursty" if mode.startswith("bursty") else mode
            cmd = [sys.executable, "-B", str(HERE/"placement.py"), "--scenario", scenario, "--strategy", tag,
                   "--seed", str(seed), "--split", split, "--n", str(n), "--out", str(path)]
            if scenario == "bursty":
                cmd += ["--rate", mode.split("-")[1]]
            cmd += ["--offset","400"] if split == "dev" else ["--cohort",str(a.cohort.resolve())]
            with (root/"logs"/(name+".log")).open("a") as log:
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=min(360, seconds-10))
        rows, summary = read_trial(path, n)
        trials.append(dict(split=split, mode=mode, strategy=tag, seed=seed, **summarize(rows,summary)))
        with (root/"trials.csv").open("w") as f:
            writer = csv.DictWriter(f,fieldnames=trials[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(trials)

    def sweep(split, tags, seeds):
        for seed in seeds:
            for i, mode in enumerate(MODES if seed%2 else MODES[::-1]):
                order = list(tags if seed%2 else tags[::-1])
                offset = (2*seed+i)%len(order)
                for tag in order[offset:]+order[:offset]:
                    trial(split,mode,tag,seed)

    sweep("dev", FIXED, (1,2))
    decision = freeze_fixed(trials)
    frozen = root/"fixed_baseline.json"
    if frozen.exists() and json.loads(frozen.read_text()) != decision:
        raise ValueError("Frozen baseline differs on resume")
    frozen.write_text(json.dumps(decision,indent=2)+"\n")
    print("FROZEN",decision["winner"],flush=True)
    final = tuple(dict.fromkeys(("gpu", SHORT, LONG, "policy", decision["winner"])))
    sweep("eval", final, (11,12,13))
    print("MEASUREMENTS_COMPLETE", len(trials),flush=True)


if __name__ == "__main__":
    main()
