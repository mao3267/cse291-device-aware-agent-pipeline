# project-01 progress vs. the Option 2 spec

Spec: CSE 291A "Option 2: CPU/GPU/NPU-Aware Agent Pipelines" (Phase 1 due **Nov 4**, Phase 2 + final
report due **Dec 10**, 2026). This file tracks every requirement in the spec: status, evidence, and
what is left. Update it together with `CLAUDE.md` whenever a run finishes or a gap closes.

**Status on December 6, 2026.** Phase 1 profiling and the Phase 2 placement evaluation are complete on the ASUS NUC 16 Pro. The final report and supporting measurements are ready for submission.

## Phase 1 run folders on the NUC

- **P1** = `2026-10-27_155708_wuklab-NUC16_phase1` — stage sweeps + 9-mapping e2e (seq/overlap, 3 rounds).
- **S3R** = `2026-10-27_182944_wuklab-NUC16_phase1-s3-fresh-prompts` — S3 sweep, fresh prompt per rep.
- **P1b** = `2026-10-28_212940_wuklab-NUC16_phase1-supplement` — ✅ 21:29–22:46, no errors
  (`scripts/run_phase1b.sh`): memory, placement, breakdown, true cold, concurrency, contention. Findings in `CLAUDE.md`.

The November coverage runs completed the remaining configurations, including the separate-process workaround for NPU generation. The [27-row placement table](results/phase1/coverage_full.csv) and [Phase 1 report](paper/phase1_4page/phase1_report.pdf) collect the results across runs.

## Phase 1 — measurement and profiling

| Requirement | Status | Evidence / notes | Remaining |
|---|---|---|---|
| Pipeline with ≥ 2 meaningful stages | ✅ | S1 embed → search → S2 rerank → S3 generate | — |
| Profile supported stages on every device | ✅ | P1, S3R: 3 stages × CPU/GPU/NPU | — |
| Vary prompt / output length | ✅ | S3: prompt 256/1k/4k × out 32/128/256 (GPU), out 128 (CPU/NPU) | — |
| Vary batch size | ✅ | S1 processed 1, 8 and 32 queries per call. End-to-end serving used one query per embedding call. | Offline passage indexing was outside the serving benchmark. |
| Vary candidate count | ✅ | S2: 10/50/100 (P1), 10/20/50/100 (P1b) | — |
| Vary concurrent requests | ✅ | Closed-loop tests used 1, 2 and 4 clients. Whole-stage NPU reranking reached 2.45–2.49 requests/s versus 2.38 for all-iGPU under closed-loop load. The Poisson sweep found similar capacity near 2.4 requests/s. | The Phase 2 tests below evaluate the high-load rule on new questions. |
| Per-stage and e2e latency | ✅ | P1 stage tables + e2e per-stage timing | — |
| Throughput | ✅ | e2e qps; S3 tok/s | — |
| Memory | ✅ | P1b `memory_load.csv`, `e2e_memory.csv`: S2 GPU 0.6–1.3 GB GTT, S2 NPU 0.63–0.98 GB, S3 GPU 1.0 GB, S3 NPU 1.35–2.03 GB (grows with MAX_PROMPT_LEN); e2e process 1.7–2.4 GB RSS | — |
| Initialization / compilation time | ✅ | P1b true cold ×3 (spread ≤ 0.3 s) vs warm cache: S2 NPU 68 vs 0.12 s, S3 NPU 10.8 vs 4.9 s, S3 GPU 3.0 vs 1.6 s, S1 GPU/NPU ≈ 1.0 s cold; CPU has no cache | — |
| Data-transfer overhead | ✅ | P1b breakdown: GPU S2 input copy 3–13 ms (≤ 10% of S2), NPU/S1 < 0.4 ms; S2 tokenization 8–35 ms is the larger host cost; S3 tokenize/detokenize < 2 ms; inter-stage payload 1.5 / 14.6 / 2.4 KB per query | — |
| Warm vs cold separated | ✅ | rep −1 = first run after compile; `load_s` separate | — |
| Energy (only if reliable) | ⏭️ skipped | **Out of scope by user decision (2026-10-28).** RAPL `energy_uj` is root-only and `sudo` needs a password. The harness still records `energy_j` (null) if it ever becomes readable | Report states energy was not measured (no reliable non-root instrumentation) |
| Actual device placement / fallback | ✅ | S1/S2: `EXECUTION_DEVICES`, no fallback. P1b `placement.csv`: every stage × device ran where asked (GPU cycles only on GPU, NPU busy 91–95% of latency only on NPU, neither on CPU), S3 included | — |
| Support matrix | ✅ | `P1/analysis/support_matrix.csv`; P1b adds the activity-based placement column | — |
| Profiles: which device under which condition | ✅ | Device-preference table in `paper/phase1_4page/phase1_report.tex` (Table 5) | — |

## Phase 2 — profile-driven placement

| Requirement | What we implemented and measured |
|---|---|
| Profile-driven placement | The runner reads a frozen profile and selects once before loading the models. Embedding and generation use the iGPU. Exact retrieval uses the CPU. The reranker sends the two longest of 20 pairs to the NPU for one client, the two shortest for two clients, and uses the iGPU for all 20 under Poisson arrivals. [Runner](scripts/placement.py) · [profile](phase2_profile.json) |
| Fixed baselines | On 60 SQuAD questions, seven fixed implementations covered six split sizes in each of four workloads over two seeds (56 trials). The 15 iGPU / 5 NPU split had the lowest mean relative p95 among placements that met the recall and F1 thresholds in every workload. [Development selection](results/phase2/dec02-fixed-baseline.json) |
| New questions and concurrent load | The policy, all-iGPU, both fixed 18/2 methods and fixed 15/5 ran on 100 fresh HotpotQA questions with one client, two clients, and Poisson arrivals at 1.0 and 2.5 requests/s. Three paired seeds gave 60 trials and 6,000 timed requests. The analysis verified matched request order and retrieved candidate IDs. [Trial counts and verification](results/phase2/dec02-verification.json) |
| End-to-end costs | Arrival-to-completion timing includes queueing, CPU search, transfers, concurrent reranking, any iGPU recheck, and generation. The models stay resident throughout a trial. Lookup and model setup are reported separately. With two clients the policy's median startup lookup was 771 ns, mean reranker setup was 7.55 s, and peak process memory was 3.16 GiB. [Grouped measurements](results/phase2/dec02-groups.csv) |
| Performance and output quality | Against fixed 15/5 the policy recovered 81.5% versus 75.5% of supporting passages, with 2.38% higher throughput and 0.75% longer p95 across four equally weighted workloads. All-iGPU also reached 81.5% recall. Against all-iGPU, policy throughput was 1.2% higher with one client and 1.5% higher with two. [Results by workload](results/phase2/DEC02_RESULTS.md) · [paired differences and quality intervals](results/phase2/dec02-policy-comparisons.csv) |
| Negative results and limitations | Whole-stage NPU offload raised p95 on the November held-out high-load test. More aggressive splits could change the top three passages and lower answer quality. The final study used matched model exports on one NUC, 100 distinct held-out questions and three timing seeds. Energy was unmeasured. [Experiment history](results/phase2/README.md) |

The proposed 3B model sensitivity check, a policy that switches the generator's prompt limit, and an exhaustive held-out oracle were outside the final evaluation. The rubric permits a lookup table. The implemented table uses workload class, and tokenized pair lengths determine which passages each branch scores.

## Deliverables and submission

| Deliverable | Location and status |
|---|---|
| Profiling harness, profiles and pipeline | [Harness](scripts/harness.py), [pipeline implementation](scripts/rag_common.py), [Phase 1 report](paper/phase1_4page/phase1_report.pdf) and [whole-stage profiles](results/phase1/coverage_full.csv) |
| Placement policy and evaluation | [Runnable policy](scripts/placement.py), [reproduction instructions and raw run locations](results/phase2/README.md), [trial measurements](results/phase2/dec02-trials.csv) and [analysis script](scripts/report_placement.py) |
| Final report | [Submission PDF](paper/final/final_report.pdf) and [LaTeX source](paper/final/final_report.tex). The PDF contains four pages of body text, one page of references and the clickable GitHub link on page one. |

**Pending as of December 6.** Upload the PDF to the Phase 2 Canvas assignment by **December 10, 2026**. The assignment accepts PDF only and says late submissions are not accepted.
