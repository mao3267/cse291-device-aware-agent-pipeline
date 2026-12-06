# Phase 2 placement on the ASUS NUC 16 Pro

The project asks when using the NPU alongside the integrated GPU helps an edge RAG application. Phase 1 profiled the three model stages on CPU, iGPU and NPU and measured all 27 whole-stage mappings. Phase 2 first tested choosing a whole-stage placement, then tried dividing one request's 20 reranking candidates across processors. In the split experiments, embedding and generation stay on the iGPU and cosine search runs on the CPU. A split of 18/2 means 18 passages on the iGPU and two on the NPU. The top three passages form the generation context.

## Final result

The final comparison completed **116 trials** on the NUC across the policy and fixed strategies. All six split sizes were screened in all four workloads. The 15 GPU / 5 shortest NPU strategy won the development comparison. On **100 fresh HotpotQA questions**, its Recall@3 fell to **75.5%**. The frozen policy reached **81.5% in every workload**. Relative to that fixed winner, it averaged **2.38% higher throughput** and **0.75% higher p95 response time** across the four equally weighted workloads. Across the three paired seeds, answer F1 improved by 3.8–4.3 percentage points depending on the workload.

All-iGPU also reached 81.5% recall. Against that simpler baseline, the policy increased throughput by 1.2% for one client and 1.5% for two clients. In bursty traffic the policy itself runs all-iGPU. At 2.5 offered requests/s, the fixed 18/2 longest method had a lower pooled p95 (6.49 s versus 7.21 s for the policy) and used more peak process memory (3.54 versus 2.11 GiB). That result is a candidate for a future rule and was observed after policy selection. The published policy remains the one frozen before evaluation.

The [final report PDF](../../paper/final/final_report.pdf) presents both phases. For the underlying measurements, start with the [per-workload results and fixed baselines](DEC02_RESULTS.md). The [paired CSV](dec02-policy-comparisons.csv) gives the individual timing seeds and quality intervals. The [verification record](dec02-verification.json) counts 56 development trials and 60 held-out trials with matched candidate IDs and request order.

## What we ran

| Study | Design and finding | Saved evidence |
|---|---|---|
| November 27, whole-stage policy | At two offered request rates, compared moving the entire reranker to the NPU with keeping it on the iGPU. The development rule chose the NPU at the higher rate. On 150 held-out HotpotQA questions, that choice raised p95 response time by 10.9% and reduced supporting-passage recall. | [Per-trial measurements](nov27-trials.csv) |
| November 28, split reranking | Tested splitting candidate pairs by length, running branches concurrently, and controls using two branches on the same device. On 350 held-out questions the 15 GPU / 5 shortest NPU split raised two-client throughput by about 5%, while recall fell about 5.8 percentage points. | [Matched comparisons](nov28-comparisons.csv) |
| November 29, scores and quality | Compared identical candidate inputs across devices and batch positions. Development screening found two 18/2 strategies. On 200 new questions, offloading the two shortest passages with two clients raised throughput 1.5% and returned the same top-three set on every question. A four-passage NPU placement preserved recall but increased p95 at both bursty rates. One isolated 5-by-256 diagnostic failed on the NPU; end-to-end 15/5 trials completed. | [Held-out results](nov29-heldout.csv), [device score checks](nov29-device-checks.json), [position selection](nov29-packing.json), [assignment comparisons](nov29-assignment.csv), [trials](nov29-trials.csv) |
| December 2, integrated policy versus fixed placement | Screened six GPU/NPU split sizes under every workload, froze one fixed comparator across the four workloads, and ran the policy and fixed placements on new HotpotQA questions. | [Final results](DEC02_RESULTS.md), [all trials](dec02-trials.csv), [development selection](dec02-fixed-baseline.json) |

## What the policy does

The [runner](../../scripts/placement.py) chooses once when the workload starts. The [profile](../../phase2_profile.json) stores the two development-selected rules and the fitted score calibration. For sequential traffic the NPU scores the two longest tokenized question–passage pairs, with an iGPU recheck near the third-ranked score. With two closed-loop clients the NPU scores the two shortest pairs. Bursty (Poisson) arrivals use the all-iGPU default. The December 2 experiment evaluates these existing rules without updating them using new test answers.

The measured response time includes queueing, tokenization, transfers, parallel reranking, any GPU recheck, and generation. A new process loads the models per trial. They remain resident for all measured requests. The December run reused earlier NPU blobs through read-only links and, for part of the run, private copies in the run folder. Persistent iGPU kernel caching was disabled. Shared-disk pressure interrupted the controller once. It resumed from complete trials with the same frozen policy and seeds. Setup times reflect the cache state in each trial. Raw logs report startup separately and record peak process memory. The selection timer measures one lookup per trial. Every request row repeats that value as metadata.

## December 2 comparison protocol

1. Run the same four workloads for every candidate: sequential, two closed-loop clients, and Poisson arrivals at 1.0 and 2.5 requests/s. Use 60 SQuAD development questions starting at index 400 and two paired order/arrival seeds. Screen all-GPU, both 18/2 methods, 16/4 packed, 15/5 adaptive-length, 12/8 and 10/10. The last two offload the shortest passages. In 16/4 four useful pairs occupy four previously calibrated positions in a ten-row NPU batch.
2. A fixed strategy is eligible if its mean development Recall@3 is at most one percentage point below all-GPU and its mean answer F1 is at most two points below all-GPU **in each workload**. Among eligible strategies, minimize mean p95 relative to the matched all-GPU run, weighting the four workloads equally. Freeze that single winner for held-out evaluation. Each scenario has one quarter of the weight.
3. On 100 new HotpotQA questions, run policy, all-GPU, both fixed 18/2 rules and the development winner if different. Use three paired seeds, 11–13. Order rotates across trials. All strategies see the same question IDs, candidate lists and request permutations for each seed. The harness uses baseline index passages plus 979 distinct context/distractor passages, giving 26,859 passages. Cohort generation excludes the 500 original evaluation IDs and the 200 from November 29, and checks normalized question text.
4. Compare policy to the fixed winner separately by workload and as the prespecified equal-weight mean of paired percentage changes. For quality, average paired differences across rounds per question before bootstrapping distinct questions. A policy run and its identical fixed strategy are also timed independently; their timing spread helps interpret small differences. The three timing seeds characterize this machine and setup.

## Reproduce on the lab NUC

Use the environment, model exports, base index and data files listed in the [project README](../../README.md). Run during your Intel reservation, in a new group run directory. Run the commands from the project checkout using the team virtual environment at `/data/project-01/.venv`. Set `$RUN` to a new directory under the team folder. Set `$END` to the reservation end with an explicit time-zone offset and leave time for validation. The commands below keep temporary files and caches under the group folder. A new empty cache can increase the time needed for the first compile.

```bash
mkdir -p "$RUN/tmp" "$RUN/cache" "$RUN/xdg"
chmod 700 "$RUN/xdg"
export TMPDIR="$RUN/tmp" XDG_CACHE_HOME="$RUN/cache" XDG_RUNTIME_DIR="$RUN/xdg"
export HF_HOME="$RUN/cache/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export NEO_CACHE_PERSISTENT=0 PYTHONDONTWRITEBYTECODE=1
/data/project-01/.venv/bin/python scripts/placement_cohort.py --out "$RUN/fresh-dec02" \
  --exclude results/phase2/nov29-cohort-ids.csv --n 100 --seed 2911202
/data/project-01/.venv/bin/python scripts/compare_placement.py --out "$RUN" \
  --cohort "$RUN/fresh-dec02" --until "$END"
/data/project-01/.venv/bin/python scripts/report_placement.py --run "$RUN" --out "$RUN/analysis"
```

The comparison driver starts a new process per trial. It can resume completed trials, and checks for complete records before counting them. Preserve a failed partial JSONL outside the expected filename before retrying it. The report script checks the full design, question IDs, retrieval candidates, device placement, and frozen comparator. Aggregate files can be reviewed without access to the NUC. Detailed request logs, model caches and datasets stay in the group folder.

## Finding the original runs

On the NUC, look under `/data/project-01/runs/` for `2026-11-27_0456_phase2-hotpot-placement`, `2026-11-28_0535_phase2-split-rerank`, `2026-11-29_0341_phase2-score-study`, and `2026-12-02_2154_phase2-final`. The November folders retain their original experiment drivers, raw results and reports. The December folder has the exact code snapshot, `logs/controller.log`, a per-request JSONL per trial, and the fresh cohort. The training and evaluation cohorts differ across studies, so make speed and quality comparisons within a study.
