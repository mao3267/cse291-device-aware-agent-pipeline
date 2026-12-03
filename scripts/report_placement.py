"""Check every paired request and summarize the final policy experiment from raw logs."""
import argparse
import csv
import json
import statistics
from pathlib import Path

import numpy as np
from compare_placement import FIXED, MODES, LONG, SHORT, read_trial, summarize, freeze_fixed


def write_csv(path, rows):
    with path.open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def analyze(root, out):
    frozen = json.loads((root/"fixed_baseline.json").read_text())
    fixed = frozen["winner"]
    final = list(dict.fromkeys(["gpu", SHORT, LONG, "policy", fixed]))
    selection = {"sequential": LONG, "two-client": SHORT, "bursty-1": "gpu", "bursty-2.5": "gpu"}
    trials, groups, comparisons = [], [], []
    all_questions = {}
    rng = np.random.default_rng(2911202)
    for split, tags, seeds, n in [("dev", FIXED, (1,2), 60), ("eval", final, (11,12,13), 100)]:
        for mode in MODES:
            by_strategy = {t: [] for t in tags}
            for seed in seeds:
                reference = None
                for tag in tags:
                    name = f"{split}-{mode}-{tag}-r{seed}"
                    rows, run = read_trial(root/"raw"/(name+".jsonl"), n)
                    expected = selection[mode] if tag == "policy" else tag
                    assert (run["chosen_strategy"], run["requested_strategy"], run["seed"]) == (expected,tag,seed), name
                    scenario = "bursty" if mode.startswith("bursty") else mode
                    assert run["scenario"] == scenario and run["split"] == split, name
                    assert run["rate"] == (float(mode.split("-")[1]) if scenario=="bursty" else None), name
                    assert run["clients"] == (2 if mode=="two-client" else 1), name
                    reported = run["exec"]["S2"]
                    devices = [reported] if isinstance(reported, str) else reported
                    actual_devices = {dev.split(".")[0] for dev in devices}
                    assert actual_devices == ({"GPU"} if expected == "gpu" else {"GPU", "NPU"}), name
                    key = [(r["qi"],r["qid"],r["candidate_ids"]) for r in sorted(rows,key=lambda r:r["qi"])]
                    if reference is None:
                        reference = key
                    assert reference == key, f"{name}: different candidates or order"
                    ids = {r["qid"] for r in rows}
                    assert ids == all_questions.setdefault(split,ids), name
                    for r in rows:
                        assert len(set(r["candidate_ids"]))==20 and len(set(r["top3_ids"]))==3
                        assert set(r["top3_ids"]).issubset(r["candidate_ids"])
                    data = summarize(rows, run)
                    trials.append(dict(split=split,mode=mode,strategy=tag,seed=seed,**data))
                    by_strategy[tag].append((rows,data))
            for tag in tags:
                records = by_strategy[tag]
                rows = [row for batch,_ in records for row in batch]
                metrics = [m for _,m in records]
                def mean(k):
                    return statistics.mean(m[k] for m in metrics)
                groups.append(dict(split=split, mode=mode, strategy=tag, rounds=len(seeds), n=len(rows),
                                   p50_ms=np.quantile([r["e2e_ms"] for r in rows],.5),
                                   p95_ms=np.quantile([r["e2e_ms"] for r in rows],.95),
                                   qps=mean("qps"), recall=mean("recall"), f1=mean("f1"), em=mean("em"),
                                   max_rss_gib=max(m["peak_rss_gib"] for m in metrics),
                                   rerank_setup_s=mean("rerank_load_s"),
                                   median_lookup_ns=np.median([m["selection_ns"] for m in metrics])))
            if split != "eval":
                continue
            for tag in dict.fromkeys([fixed, "gpu", selection[mode]]):
                policy = by_strategy["policy"]
                base = by_strategy[tag]
                changes = [100*(a["p95_ms"]/b["p95_ms"]-1) for (_,a),(_,b) in zip(policy,base)]
                qps = [100*(a["qps"]/b["qps"]-1) for (_,a),(_,b) in zip(policy,base)]
                pair = dict(mode=mode, comparator=tag, mean_paired_p95_pct=statistics.mean(changes),
                            p95_pct_by_seed=json.dumps(changes), mean_paired_qps_pct=statistics.mean(qps),
                            qps_pct_by_seed=json.dumps(qps))
                agreement = []
                for (aa, _), (bb, _) in zip(policy, base):
                    baseline_ranks = {r["qid"]: set(r["top3_ids"]) for r in bb}
                    agreement.extend(set(r["top3_ids"]) == baseline_ranks[r["qid"]] for r in aa)
                pair["top3_set_match_pct"] = 100 * statistics.mean(agreement)
                for metric in ["recall_top","f1","em"]:
                    diff = []
                    for (aa,_),(bb,_) in zip(policy,base):
                        aa = sorted(aa,key=lambda r:r["qid"])
                        bb = sorted(bb,key=lambda r:r["qid"])
                        diff.append([x[metric]-y[metric] for x,y in zip(aa,bb)])
                    per_q = np.mean(diff,axis=0)
                    samples = rng.choice(per_q,(3000,n),replace=True).mean(axis=1)
                    pair[metric+"_delta_pp"] = 100*np.mean(per_q)
                    pair[metric+"_ci95_pp"] = json.dumps((100*np.quantile(samples,[.025,.975])).tolist())
                comparisons.append(pair)
    assert all_questions["dev"].isdisjoint(all_questions["eval"])
    assert freeze_fixed([r for r in trials if r["split"]=="dev"]) == frozen
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/"dec02-trials.csv",trials)
    write_csv(out/"dec02-groups.csv",groups)
    write_csv(out/"dec02-policy-comparisons.csv",comparisons)
    summary = dict(fixed_strategy=fixed, development_trials=sum(r["split"]=="dev" for r in trials),
                   evaluation_trials=sum(r["split"]=="eval" for r in trials),
                   development_questions=len(all_questions["dev"]), fresh_questions=len(all_questions["eval"]),
                   evaluation_measurements=sum(r["n"] for r in trials if r["split"]=="eval"),
                   dev_measurements=sum(r["n"] for r in trials if r["split"]=="dev"),
                   paired_question_order_and_candidate_ids_verified=True)
    by_mode = [r for r in comparisons if r["comparator"]==fixed]
    summary["equal_weight_mean_paired_p95_change_pct"] = statistics.mean(r["mean_paired_p95_pct"] for r in by_mode)
    summary["equal_weight_mean_paired_qps_change_pct"] = statistics.mean(r["mean_paired_qps_pct"] for r in by_mode)
    (out/"dec02-verification.json").write_text(json.dumps(summary,indent=2)+"\n")
    (out/"dec02-fixed-baseline.json").write_text(json.dumps(frozen,indent=2)+"\n")
    report = ["# December 2 placement comparison", "",
              f"The development sweep selected **{fixed}** as the best fixed strategy across four equally weighted workloads. "
              f"Selection used {summary['development_trials']} trials on {summary['development_questions']} SQuAD questions. "
              f"The held-out comparison used {summary['evaluation_trials']} trials and {summary['evaluation_measurements']:,} requests "
              f"on the same {summary['fresh_questions']} new HotpotQA questions, with three order and arrival seeds.", "",
              "Each table entry compares two separately executed end-to-end runs on the same workload. "
              "Tail latency and throughput changes are the mean of three paired seed-level percentage changes. "
              "Positive recall and F1 differences favor the policy. Negative latency differences mean faster responses.", "",
              "| Workload | Policy reranking | Policy p95 change | Policy throughput change | Recall change | Answer F1 change |",
              "|---|---|---:|---:|---:|---:|"]
    names = {"sequential": "One client", "two-client": "Two clients",
             "bursty-1": "Poisson, 1 request/s", "bursty-2.5": "Poisson, 2.5 requests/s"}
    rules = {"sequential": "18 GPU / 2 longest NPU, GPU recheck",
             "two-client": "18 GPU / 2 shortest NPU", "bursty-1": "All-iGPU", "bursty-2.5": "All-iGPU"}
    for row in by_mode:
        mode = row["mode"]
        report.append(f"| {names[mode]} | {rules[mode]} | {row['mean_paired_p95_pct']:+.1f}% | "
                      f"{row['mean_paired_qps_pct']:+.1f}% | {row['recall_top_delta_pp']:+.1f} pp | "
                      f"{row['f1_delta_pp']:+.1f} pp |")
    report += ["", f"Equal-weight mean changes relative to the frozen fixed strategy were "
               f"{summary['equal_weight_mean_paired_p95_change_pct']:+.2f}% in p95 response time and "
               f"{summary['equal_weight_mean_paired_qps_change_pct']:+.2f}% in throughput.", "",
               "## Absolute measurements", "",
               "p95 pools the responses from the three seeds. Throughput is the mean over trials. "
               "Memory is maximum sampled process RSS. Setup and policy lookup precede measured arrivals.", "",
               "| Workload | Requested strategy | p95 (ms) | Requests/s | Recall@3 | Answer F1 | Max RSS (GiB) |",
               "|---|---|---:|---:|---:|---:|---:|"]
    for g in groups:
        if g["split"] == "eval":
            report.append(f"| {names[g['mode']]} | {g['strategy']} | {g['p95_ms']:.1f} | {g['qps']:.3f} | "
                          f"{g['recall']:.3f} | {g['f1']:.3f} | {g['max_rss_gib']:.2f} |")
    report += ["", "The per-round timing changes, top-three agreement and paired 95% quality intervals are in "
               "[the comparison table](dec02-policy-comparisons.csv). Bootstrap intervals resample unique questions. "
               "The [grouped measurements](dec02-groups.csv) include setup and lookup times, and "
               "[the frozen baseline](dec02-fixed-baseline.json) includes development eligibility and scores.",
               "", "All matched conditions passed the checks for question IDs, order, and retrieved candidates. "
               "The reported timings apply to warm requests on this NUC, using the specified traffic mix and 20 rerank candidates."]
    (out/"DEC02_RESULTS.md").write_text("\n".join(report)+"\n")
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    analyze(args.run, args.out)
