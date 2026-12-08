# Profile-Driven Device Placement for a RAG Pipeline

CSE 291A (Fall 2026), Option 2. Which processor should each stage of an edge RAG pipeline run on, when the CPU, integrated GPU (iGPU) and NPU share one DRAM? Phase 1 profiled every stage on every device. Phase 2 built a workload-aware placement policy and evaluated it on held-out questions.

```
Query → S1 embed → vector search → S2 rerank → S3 generate
```

| Stage | Model | Format |
|---|---|---|
| S1 | bge-small-en-v1.5 | OpenVINO FP16, static shape `[b, 64]` |
| Search | exact cosine similarity (numpy, CPU, about 4 ms) | not a placement choice |
| S2 | bge-reranker-base | OpenVINO FP16, 256-token static shapes in the final policy. The adaptive 15/5 baseline also uses 128-token shapes. |
| S3 | Qwen2.5-1.5B-Instruct | OpenVINO INT4, symmetric channel-wise |

**Status:** Both phases have run on the ASUS NUC 16 Pro. Phase 1 assigned each whole model to one device and found all-iGPU fastest for sequential requests. In Phase 2 the runner picks a placement when the workload starts and can split the reranker's 20 candidates between the iGPU and NPU. On 100 fresh HotpotQA questions, the policy reached **81.5%** supporting-passage recall versus **75.5%** for the best fixed split chosen on development data. Across four equally weighted workloads it had **2.38% higher throughput** and **0.75% higher p95** response time than that split.

## Final report and supporting results

| What to review | Where to find it |
|---|---|
| Final project report | [PDF for submission](paper/final/final_report.pdf) · [editable LaTeX](paper/final/final_report.tex) |
| Phase 1 stage times and whole-stage placements | [Profiling report](paper/phase1_4page/phase1_report.pdf) · [all 27 measured placements](results/phase1/coverage_full.csv) |
| Phase 2 development sweep and baseline eligibility | [All seven implementations](results/phase2/dec02-fixed-baseline.json) · [trial measurements](results/phase2/dec02-trials.csv) |
| Held-out results, figures and uncertainty | [Per-workload results](results/phase2/DEC02_RESULTS.md) · [absolute measurements](results/phase2/dec02-groups.csv) · [paired comparisons and intervals](results/phase2/dec02-policy-comparisons.csv) |
| Earlier split experiments, NUC reproduction and validation | [Experiment guide and run locations](results/phase2/README.md) · [final verification record](results/phase2/dec02-verification.json) |
| Requirement checklist and submission status | [`progress.md`](progress.md) |

The final report embeds its tables and figures in the LaTeX source. To rebuild the PDF, run `pdflatex final_report.tex` twice from `paper/final/`.

## Phase 1 results: whole-stage placement

Report: [`paper/phase1_4page/phase1_report.pdf`](paper/phase1_4page/phase1_report.pdf).

Sequential end-to-end runs on 100 SQuAD dev questions (20 candidates, top-3 passages, S1 on the iGPU):

| S2 | S3 | Median (ms) | q/s | recall@3 | F1 |
|---|---|---:|---:|---:|---:|
| iGPU | iGPU | **437** | **2.23** | 0.87 | 0.36 |
| NPU | iGPU | 573 | 1.73 | 0.82 | 0.34 |
| iGPU | NPU | 843 | 1.19 | 0.87 | 0.38 |
| iGPU | CPU | 1866 | 0.52 | 0.87 | 0.34 |
| CPU | CPU | 3845 | 0.26 | 0.87 | 0.34 |

- All 9 stage × device pairs run with no silent fallback, and all 27 mappings were measured.
- All-iGPU had the highest sequential throughput. Across the three embedding devices, the largest spread in median latency with the other stages fixed was 28 ms.
- An NPU reranker lowers recall@3 and helps only near saturation: +4% closed-loop throughput, with the same Poisson capacity within noise (about 2.4 q/s).
- Concurrent NPU reranking slowed iGPU decoding by 58% in both the thread and process controls, consistent with contention for shared hardware resources.
- Quality differences come from 100 questions and have no confidence intervals. Energy was not measured.

## Phase 2 results: workload-aware placement

Phase 2 keeps embedding and generation on the iGPU and exact search on the CPU, and decides where the reranker scores its 20 candidate passages. A split of 18/2 means 18 passages on the iGPU and two on the NPU; the top three passages form the generation context. [`scripts/placement.py`](scripts/placement.py) chooses once per workload, before model initialization, using the rules and score calibration frozen in [`phase2_profile.json`](phase2_profile.json).

| Scenario | Reranking placement chosen by the policy |
|---|---|
| One client (`sequential`) | Send the two longest tokenized pairs to the NPU and the other 18 to the iGPU. Calibrate the two NPU scores, then recheck offloaded passages close to the third-place cutoff on the iGPU. |
| Two closed-loop clients (`two-client`) | Send the two shortest pairs to the NPU and the other 18 to the iGPU. Merge the scores in original candidate order. |
| Poisson arrivals (`bursty`) | Keep all 20 passages on the iGPU. |

**Final comparison (December 2).** A development sweep of seven fixed strategies, all-iGPU plus six split sizes (56 trials, 60 SQuAD questions) selected **15 GPU / 5 shortest NPU** (`5-short-adaptive-raw`) as the best single fixed strategy. The policy and the fixed strategies then ran 60 held-out trials (6,000 requests) on 100 new HotpotQA questions with three paired order/arrival seeds. Changes below are policy minus that fixed winner; negative p95 changes are faster.

| Workload | Policy reranking | p95 change | Throughput change | Recall@3 change | Answer F1 change |
|---|---|---:|---:|---:|---:|
| One client | 18 iGPU / 2 longest NPU, iGPU recheck | +0.5% | +4.4% | +6.0 pp | +4.3 pp |
| Two clients | 18 iGPU / 2 shortest NPU | +0.1% | +4.3% | +6.0 pp | +3.8 pp |
| Poisson, 1 request/s | All-iGPU | −2.2% | −0.0% | +6.0 pp | +3.8 pp |
| Poisson, 2.5 requests/s | All-iGPU | +4.6% | +0.8% | +6.0 pp | +3.8 pp |

- **Quality, not speed, separates the policy from the fixed winner.** Offloading five passages lowered Recall@3 to 75.5%; every policy placement kept 81.5%. Equal-weight means: +2.38% throughput, +0.75% p95.
- **All-iGPU is nearly as good.** It also reached 81.5% recall. The policy's NPU splits raised throughput over all-iGPU by only 1.2% (one client) and 1.5% (two clients), at a memory cost: peak process RSS of 3.40 vs 2.05 GiB for one client.
- **Whole-stage NPU offload hurt.** In the November 27 study, moving the entire reranker to the NPU at high load raised held-out p95 by 10.9% and lowered recall.
- **A possible better bursty rule, found after the fact.** At 2.5 requests/s the fixed 18/2-longest split had a lower pooled p95 than the policy's all-iGPU choice (6.49 s vs 7.21 s) with more memory (3.54 vs 2.11 GiB). The published policy is still the one frozen before evaluation.
- **Limitations.** One NUC, warm requests, 20 rerank candidates, 100 held-out questions and three timing seeds. Energy was not measured.

Full tables with absolute p95, throughput and memory: [`results/phase2/DEC02_RESULTS.md`](results/phase2/DEC02_RESULTS.md).

### How Phase 2 got there

| Study | What it showed |
|---|---|
| Nov 27, whole-stage policy | Choosing the NPU for the whole reranker at high load raised p95 by 10.9% on 150 held-out questions. |
| Nov 28, split reranking | Splitting candidates across both devices worked; 15/5 raised two-client throughput about 5% but cost about 5.8 pp recall. |
| Nov 29, scores and quality | Development screening found the two 18/2 rules. On 200 new questions, offloading the two shortest passages raised two-client throughput 1.5% and kept the same top three passages on every question. |
| Dec 2, policy vs best fixed | The final held-out comparison above. |

Details, protocol and saved evidence for each study: [Phase 2 experiment guide](results/phase2/README.md).

## Repository layout

| Path | Contents |
|---|---|
| `config.yaml` | NUC paths, model names and base dataset locations |
| `scripts/rag_common.py` | Shared pipeline code: encoders, index, LLM, `RemoteLLM`, EM/F1, run folders |
| `scripts/build_corpus.py`, `scripts/build_index.py` | Build the corpus and the passage index |
| `scripts/smoke.py` | Support-matrix smoke test |
| **Phase 1** | |
| `scripts/harness.py` | Measurement harness |
| `scripts/run_phase1*.sh`, `scripts/run_s3_rerun.sh` | Experiment drivers, one write-once run folder each |
| `scripts/analyze_phase1.py`, `scripts/analyze_phase1c.py` | Tables and figures from a run folder |
| `results/phase1/` | Measurements for all 27 whole-stage placements |
| `paper/phase1_4page/`, `paper/merged/` | Phase 1 report, earlier draft and their figures |
| **Phase 2** | |
| `scripts/placement.py`, `phase2_profile.json` | Workload selector, split reranker and frozen profile |
| `scripts/placement_cohort.py`, `scripts/compare_placement.py`, `scripts/report_placement.py` | Prepare the held-out cohort, run matched trials and summarize results |
| `results/phase2/` | Experiment guide, trial measurements, baseline selection and held-out comparisons |
| `paper/final/` | Final project report covering both phases, with self-contained source |
| **Project notes** | |
| `proposal.md`, `progress.md`, `CLAUDE.md` | Proposal, requirement checklist, full project notes |

Models, datasets, caches and `runs/` are gitignored and stay on the lab machine.

## Setup

Tested on an Intel Core Ultra 7 356H (Arc iGPU, NPU, 96 GB DDR5) with Ubuntu 24.04, kernel 7.0 and NPU driver 1.33.0.

```bash
python3 -m venv .venv
.venv/bin/pip install openvino==2026.4.1 openvino-genai==2026.4.1.0 openvino-tokenizers==2026.4.1.0 \
  optimum-intel==2.2.0 nncf==3.4.0 transformers==5.5.4 datasets==5.0.1 numpy pandas matplotlib
```

There is no requirements file; these are the main packages. Each run folder holds the exact `pip_freeze.txt`. On the lab NUC the team environment already exists at `/data/project-01/.venv`; the commands below write `.venv/bin/python` for a local checkout.

`config.yaml` uses absolute paths under `/data/project-01`. Change them to run elsewhere.

**Models.** These commands are reconstructed from the project notes, as there is no export script. S3 must be symmetric: an asymmetric export generates garbage on the NPU.

```bash
.venv/bin/optimum-cli export openvino -m BAAI/bge-small-en-v1.5 --task feature-extraction --weight-format fp16 models/bge_small_en_v15_ov_fp16
.venv/bin/optimum-cli export openvino -m BAAI/bge-reranker-base --task text-classification --weight-format fp16 models/bge_reranker_base_ov_fp16
.venv/bin/optimum-cli export openvino -m Qwen/Qwen2.5-1.5B-Instruct --weight-format int4 --sym --ratio 1.0 --group-size -1 models/qwen25_1_5b_ov_int4_sym_cw
```

**Data.** Place the SQuAD v1.1 training and validation Parquet files in `datasets/rag-squad/raw/plain_text/` and the HotpotQA distractor validation file in `datasets/rag-hotpotqa/raw/distractor/`. Then build the 25,880-passage corpus and its index.

```bash
.venv/bin/python scripts/build_corpus.py
.venv/bin/python scripts/build_index.py GPU
```

## Running

### Phase 1: profiling

```bash
# One stage on one device
.venv/bin/python scripts/harness.py stage S2 --device NPU --cands 20

# End to end: sequential, overlapped, or under load
.venv/bin/python scripts/harness.py e2e --map S1=GPU,S2=GPU,S3=GPU
.venv/bin/python scripts/harness.py e2e --map S1=GPU,S2=NPU,S3=GPU --overlap
.venv/bin/python scripts/harness.py e2e --map S1=GPU,S2=GPU,S3=GPU --arrival poisson --rate 2.0

# S3 decode next to a reranker on another device
.venv/bin/python scripts/harness.py contend --device GPU --agg-device NPU --aggressor rerank --mode process

# Full experiments and analysis
bash scripts/run_phase1.sh
.venv/bin/python scripts/analyze_phase1.py runs/<run-folder>
```

Results are JSONL rows, written to `scratch/` unless `--out` is set. Run scripts create `runs/<date>_<host>_<name>/` with the code snapshot, environment and raw results; treat these folders as write-once.

### Phase 2: placement

Inspect a decision on any machine. `--show` prints the chosen strategy without loading models and needs only the standard library. Bursty traffic needs an offered rate.

```bash
python3 scripts/placement.py --scenario sequential --show
python3 scripts/placement.py --scenario two-client --show
python3 scripts/placement.py --scenario bursty --rate 2.5 --show
```

Run one trial on the NUC, either with the policy or with a fixed strategy (`gpu`, `2-short-fixed-raw`, `2-long-fixed-boundary`, `4-short-packed`, `5-short-adaptive-raw`, `8-short-fixed-raw`, `10-short-fixed-raw`):

```bash
.venv/bin/python scripts/placement.py --scenario two-client --strategy policy --seed 11 --out <new-file>.jsonl
```

The full December 2 comparison takes three commands: `placement_cohort.py` builds the fresh held-out cohort, `compare_placement.py` runs the development sweep, freezes the fixed comparator and executes the matched held-out trials, and `report_placement.py` checks and summarizes them. For a single `placement.py` trial, `--split eval` without `--cohort` uses the original HotpotQA evaluation questions; the December comparison passes the fresh cohort explicitly. The [Phase 2 experiment guide](results/phase2/README.md#reproduce-on-the-lab-nuc) has the exact commands and the cache and environment variables needed on the NUC.

## Known issue

An NPU `LLMPipeline` and any other NPU model in one process fail at first inference (`zeMemAllocHost`, `ZE_RESULT_ERROR_INVALID_NULL_HANDLE`). This worked on Oct 27 and the cause of the change is unknown. As a workaround, `harness.py e2e --s3-process auto` runs S3 in its own process when needed, which adds 0.4–0.6 ms per call.

## Authors

Ting-Yu Yu, Cheng-Yang Wu, Jonas Tsai, Vincent Chen
