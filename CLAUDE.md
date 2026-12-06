# project-01 — CSE 291A: Profile-Driven Device Placement for a RAG Pipeline

This file **overrides `/data/CLAUDE.md`** for all work under `/data/project-01`.
Where the two conflict, follow this file. Anything not covered here falls back
to the global file.

**Standing rule (from the user):** whenever you change anything this file
describes — models, datasets, env, code layout, findings, TODOs, disk state —
update this file in the same step. Do not leave it stale.

**Progress tracking:** `progress.md` maps every requirement of the Option 2 spec to its
status, evidence (run folder) and what is left. Update it together with this file
whenever a run finishes or a gap closes.

**Self-contained rule (from the user, 2026-10-27):** every file this project
creates or uses lives **inside `/data/project-01/`**: code, models, datasets,
the Python venv, HF caches, run outputs, scratch. Do not write project files to
`/data/models`, `/data/datasets`, `/data/envs`, `/data/runs`, `/data/scratch`,
`~/.cache` or `/home/wuklab`. This overrides the global `/data` layout table.
Set `HF_HOME=/data/project-01/cache/hf` for any Hugging Face download or export,
so nothing lands in `~/.cache/huggingface`.

---

## Project

- Proposal: `proposal.md` (Option 2). RAG only — the Whisper/Stable Diffusion
  alternative was dropped; do not reintroduce it.
- Pipeline: `Query → S1 embed (bge-small-en-v1.5) → vector search → S2 rerank (bge-reranker-base) → S3 generate (Qwen2.5-1.5B-Instruct, symmetric INT4)`.
- Phase 1 measured all 27 whole-stage placements on the ASUS NUC 16 Pro. Phase 2 used those profiles to narrow the decision to reranking and tested one placement per workload against fixed alternatives.
- Deadlines: **Phase 1 — Nov 4** (extended from Oct 28), Phase 2 / final report — Dec 10 (2026).

## Current handoff (December 5, 2026)

The final comparison is complete. The [placement runner](scripts/placement.py) keeps embedding and generation on the iGPU and retrieval on the CPU. For one client it offloads the two longest reranking pairs to the NPU and rechecks scores near the cutoff. For two clients it offloads the two shortest. Both Poisson workloads use all-iGPU reranking. The [frozen profile](phase2_profile.json) stores those choices and the score calibration.

The campaign comprised 56 development trials and 60 held-out trials. On 100 fresh HotpotQA questions the policy and all-iGPU both achieved 81.5% Recall@3. The development-selected 15/5 split achieved 75.5%. Against 15/5 the policy averaged 2.38% higher throughput and 0.75% longer p95. The [experiment guide](results/phase2/README.md) gives the per-workload comparisons, reproduction commands and original NUC run locations.

The [final report PDF](paper/final/final_report.pdf) includes the GitHub URL on page one. See the [progress tracker](progress.md) for submission status. The notes below preserve the environment and measurements recorded during Phase 1.

## Machine facts (verified 2026-10-27, supersede the global file)

- Kernel is **7.0.0-31-generic** (global file's 6.17 is stale). `xe` and `intel_vpu` load fine.
- 16 CPUs, no HT · AVX2 + AVX-VNNI · **no AVX-512, no AMX**.
- 96 GB DDR5 shared by CPU, iGPU, NPU (bandwidth contention is in scope).
- iGPU compute **is** installed (Level Zero + OpenCL, `intel-opencl-icd 26.18`).
- NPU user-space **is** installed (`intel-level-zero-npu 1.33`). OpenVINO lists CPU, GPU, NPU.
- The October 28 disk check found about 38 GB free on `/`. Shared-disk pressure interrupted the December controller. Check current free space before a new NUC run and keep project outputs under the team directory.

## Environment

- Python venv: **`/data/project-01/.venv`** (OpenVINO / GenAI / tokenizers 2026.4.1,
  optimum-intel 2.2.0, nncf 3.4.0, transformers 5.5.4, datasets 5.0.1).
  Use `.venv/bin/python`; do not install into envs in `/data/envs/`.
  Moved from `/home/wuklab/ph1` on 2026-10-27 (shebangs + `pyvenv.cfg` rewritten;
  imports and `optimum-cli` verified). If it ever breaks, recreate it in place, not elsewhere.
- `matplotlib` and `pandas` are installed (analysis + figures work). Missing: `faiss-cpu` (optional —
  numpy brute force is enough at ~26k × 384), `evaluate` (EM/F1 can be hand-written).
  torch is the CUDA build (`+cu130`, ~3 GB wasted) — prefer CPU torch on rebuild.
- llama.cpp: `/data/repos/llama.cpp/build-vulkan/bin` (Vulkan iGPU) and `build-cpu`.
  **No NPU backend** — llama.cpp is a CPU/iGPU cross-check only. These shared
  binaries are a read-only system tool (exception to the self-contained rule);
  any GGUF files this project uses go in `models/`.

## Instrumentation (verified 2026-10-28, all readable without root)

- **GPU (xe)**: this process's `/proc/self/fdinfo/*` with `drm-driver: xe` → `drm-resident-gtt`
  (GPU memory) and `drm-cycles-ccs` (compute-engine busy cycles). Used to prove a stage ran on the iGPU.
- **NPU (intel_vpu)**: fdinfo `drm-total-memory` / `drm-resident-memory`; device-wide busy counter
  `/sys/class/accel/accel0/device/npu_busy_time_us` (other NPU users would show up too — record load).
- **True cold start**: OV property `NPU_BYPASS_UMD_CACHING=YES` (`harness.py --cold`) instead of deleting
  `~/.cache/ze_intel_npu_cache`; GPU kernel cache off with env `NEO_CACHE_PERSISTENT=0`.
- **Zero-copy inputs**: `core.get_default_context(dev).create_host_tensor(...)` (GPU, NPU);
  `CompiledModel.get_context` does not exist in this OV build.
- **Energy: skipped (user decision, 2026-10-28)** — do not work on it unless the user asks. RAPL
  `/sys/class/powercap/intel-rapl:0/energy_uj` is root-only and `sudo` needs a password; the harness
  records `energy_j` (null) and would fill it if the file became readable. Package-level only.
- `intel_gpu_top` does not work with the xe driver ("no i915 devices"); use fdinfo instead.

## Runtime rules

1. **OpenVINO is the primary runtime** — it is the only one covering all three
   devices. All cross-device comparisons are made within OpenVINO with model and
   precision held fixed.
2. Record every stage×device result in the support matrix, including failures
   and silent CPU fallback. A wrong-output device is a finding, not a bug to hide.
3. Separate cold start (load/compile) from warm runs in every measurement.
4. Do not change model or precision between devices within one comparison.

## Known status / findings

- Qwen2.5-1.5B OV int8 (`/data/models/qwen25_1_5b_ov_int8` — a pre-existing shared export,
  not part of this project; history only, asymmetric uint8 weights):
  CPU ✓ (0.5 s/16 tok), iGPU ✓ (0.3 s/16 tok), **NPU compiles but emits garbage**
  (OV 2026.3 and 2026.4.1).
- **Fixed by symmetric INT4 channel-wise export** (`qwen25_1_5b_ov_int4_sym_cw`,
  `--weight-format int4 --sym --ratio 1.0 --group-size -1`; lm_head stays int8_asym).
  Smoke test (greedy, 32 tok, warm): CPU 0.16 s, iGPU 0.13 s, NPU 0.50 s — all three
  answer correctly. Load: CPU 0.7 s, iGPU 1.7 s, NPU 1.3 s. This is the S3 model.
- bge-small-en-v1.5 and bge-reranker-base OV FP16, static shape [2,128]: run on
  CPU / iGPU / NPU with no fallback (EXECUTION_DEVICES checked); embeddings cos = 1.000
  vs CPU, reranker logits agree within 0.01. Compile: embed 0.4 / 0.7 / 1.2 s,
  rerank 2.9 / 3.7 / 3.7 s (CPU / GPU / NPU). NPU needs static shapes — reshape first.
- **Phase 1 results (2026-10-27, FP16 encoders, INT4 LLM, OV 2026.4.1):**
  - No silent fallback for S1/S2 (EXECUTION_DEVICES). S1 is negligible (2–8 ms at batch 1).
  - S2 rerank (seq 256), warm median: 10 cands CPU 1071 / GPU 72 / NPU 82 ms; 100 cands CPU 10.3 s /
    GPU 519 ms / **NPU 14.2 s with a 21-min compile** (50 cands: 242 s compile). NPU breaks down at large shapes.
  - S2 on NPU changes rerank order: recall@3 0.83 vs 0.87, F1 0.34 vs 0.36 (GPU = CPU outputs exactly).
  - S3 (fresh prompts): TTFT 256/1k/4k tok — GPU 39/146/669 ms, NPU 374/785/2578, CPU 814/2988/13634;
    decode GPU 69–76 tok/s, NPU 47–58, CPU 40–57. GenAI prefix cache makes repeated prompts look instant
    on CPU/GPU — always vary prompts when measuring TTFT.
  - e2e (dev, 20 cands, top-3): best sequential = all-GPU 2.23 q/s, median 437 ms/query. Best overlap =
    S2 on NPU + S3 on GPU, 2.50 q/s (+5% vs all-GPU overlap 2.38) at the cost of the recall/F1 drop above.
    S2 on CPU caps at ~0.4 q/s. Std across 3 rounds ≤ 0.01 q/s.
  - NPU compile cache lives in `~/.cache/ze_intel_npu_cache` (system-managed); P1 NPU load_s values partly hit
    it. Measure true cold start with `--cold` (bypass), not by deleting the cache.
- **Phase 1 supplement (P1b) `runs/2026-10-28_212940_wuklab-NUC16_phase1-supplement/` (21:29–22:46, no errors;
  read `analysis/summary.md`).** Confirms the 21:20 smoke tests:
  - **Placement verified for every stage × device** (`placement.csv`): GPU runs show GPU compute cycles and 0 NPU
    busy; NPU runs show NPU busy = 91–95% of latency and 0 GPU cycles; CPU runs show neither. S3 included.
  - **True cold start** (`--cold`, 3 rounds, spread ≤ 0.3 s) vs warm-cache load_s: S1 GPU 1.0 vs 0.44 s, NPU 1.0 vs
    0.07 s; S2 GPU 3.8 vs 3.1 s, **NPU 68 vs 0.12 s**; S3 GPU 3.0 vs 1.6 s, **NPU 10.8 vs 4.9 s** (MAX_PROMPT_LEN 1152).
    CPU has no compile cache (S1 0.39, S2 3.3, S3 0.67 s either way). Uncached NPU S2 at 50 cands: 241 s.
  - **NPU S3 TTFT depends on the compiled MAX_PROMPT_LEN**: 256-token prompt 99.6 ms at 384 vs 366 ms at 4224;
    1k prompt 771 vs 779 ms. Decode tpot does not change. NPU S3 memory grows with it: 1.35 / 1.89 / 2.03 GB at
    384 / 1152 / 4224.
  - **Model memory** (load peak − baseline, `memory_load.csv`): S1 32–130 MB GTT / 67–91 MB NPU; S2 GPU 0.6–1.3 GB
    GTT (grows with cands; 2.0 GB run peak at 100), S2 NPU 0.63 / 0.73 / 0.98 GB at 10 / 20 / 50 cands (+1.7–3.2 GB
    RSS during an uncached compile); S3 GPU 1.0 GB GTT; S3 CPU 0.13 GB RSS at load, 3.0–3.7 GB run peak.
    Whole e2e process: 1.7–2.4 GB RSS; system used ≈ 24–25 GB of 96 (others' processes included).
  - **Transfer is small on shared DRAM**: GPU S2 plugin input copy 3–13 ms (≤ 10% of S2), NPU and S1 < 0.4 ms.
    S2 tokenization is the larger host cost: 8–35 ms (10–15% of GPU S2). S3 tokenize/detokenize < 2 ms.
    Data handed between stages per query: query vector 1.5 KB, 20 candidate texts 14.6 KB, prompt 2.4 KB.
  - **Concurrency** (`e2e_concurrency.csv`, 100 dev q, 2 rounds): capacity all-GPU 2.38 q/s (closed c=2/4),
    S1=NPU,S2=NPU,S3=GPU 2.49 q/s (but 1.75 q/s at c=1). Light load (Poisson 1 q/s): all-GPU wins (p50 638 vs
    725 ms). Heavy load (2–2.3 q/s): S2 on NPU wins (p50 1171 vs 1261, 1714 vs 1863 ms) — a load-dependent
    placement, i.e. a Phase 2 policy input. S1 on NPU ≈ S1 on GPU everywhere. 2.3 q/s exceeds capacity
    (queues grow; back-stage wait ~1 s).
  - **Overlap slowdown is shared-memory contention, not the GIL** (3 rounds, `contention.csv`): GPU S3 decode
    (1k prompt) 14.0 ms/token alone, 22.1 with NPU S2 rerank in a thread *or* a separate process, 14.2 with a
    tokenize-only thread, 15.2 with CPU rerank in a process. NPU S3 decode 18.6 → 31.5 ms/token with GPU rerank.
    The NPU aggressor slows too (4.4 it/s vs ≈5.8 alone). GPU + NPU running together is the costly pair.
  - This run's `analysis/` was regenerated 2026-10-28 (user-approved) after the `breakdown_S3` fix (group NPU
    rows by MAX_PROMPT_LEN); only that table changed. The run-time output is kept in `analysis_at_runtime/`;
    `analysis/REGENERATED.txt` records the git rev. `analyze_phase1.py` refuses an existing `analysis/`.
- **Sequence length, padding and truncation (S1/S2), measured 2026-10-27 21:31** (ad-hoc check, not in
  a run folder; load avg 1.3). Encoders use static `[batch, seq]`, `padding="max_length"`, hard truncation
  (S2: `only_second`, so the passage is cut and the query is kept). Pad positions are fully computed.
  - S1 queries (seq 64): token length median 22 / max 39 (SQuAD dev), median 28 / max 61 (HotpotQA);
    0% truncated, 54–65% of compute is padding. Batch=1 latency is overhead-bound on GPU/NPU
    (GPU ~2.1 ms, NPU 1.8→2.4 ms, CPU 4.8→7.9 ms for seq 32→64). **Keep seq 64.**
  - S2 pairs (seq 256), the real e2e candidates (100 dev q × 20): median 176, p90 267, **12.6% truncated,
    30% of compute is padding**. Longest pair per query: median 313, so picking one shape per batch saves nothing.
  - S2 latency, 20 cands, seq 128 / 192 / 256: CPU 994 / 1510 / 2044 ms, GPU 48 / 73 / 99 ms,
    NPU 66 / 109 / 158 ms (NPU compile 27 s / 47 s at 128 / 192). Linear in seq with ~0 fixed cost per call
    (NPU worse than linear), so padding waste ≈ the same share of S2 latency.
  - Phase 1 keeps seq 256 on all devices for a fair comparison; report padding/truncation as a known property.
  - S1 sweep `batch` = number of **queries** per call (dev questions, seq 64), not passages. The e2e pipeline
    always runs S1 at batch 1; passages were embedded offline by `build_index.py` (not timed).
- llama.cpp Vulkan, Qwen2.5-3B Q4_K_M: pp256 ≈ 377 t/s, tg32 ≈ 14.5 t/s.

## Phase 1 implementation record

- [x] Download + export bge-small-en-v1.5 and bge-reranker-base to OV IR (FP16).
- [x] Export Qwen2.5-1.5B to INT4 symmetric OV IR; NPU now correct.
- The proposed OpenVINO 3B sensitivity study was deferred. Both project phases used the 1.5B generator for matched placement comparisons.
- [x] Fetch Wikipedia passages, SQuAD v1.1, HotpotQA → `rag-corpus/v1`.
- [x] matplotlib installed in `.venv` (vector index: numpy brute force).
- [x] Passage index `datasets/rag-corpus-index/v1_bge-small-fp16_seq256` (`scripts/build_index.py`).
- [x] Pipeline runner + harness (`scripts/harness.py`), smoke-tested on all three devices.
- [x] Initial Phase 1 sweep: `runs/2026-10-27_155708_wuklab-NUC16_phase1/` (15:57–18:28), analysis in its
  `analysis/` (read `analysis/NOTES.md` first). S3 sweep re-done with fresh prompts per rep:
  `runs/2026-10-27_182944_wuklab-NUC16_phase1-s3-fresh-prompts/`.
  In this first sweep, **S3 was fixed on iGPU** for the nine main end-to-end mappings
  (S1, S2 ∈ CPU/GPU/NPU; S3=GPU) × sequential/overlap × 3 interleaved rounds + all-CPU/all-NPU refs.
- [x] Harness extended (2026-10-28): memory peaks, activity-based placement, S1/S2 transfer breakdown,
  `--cold`, closed/Poisson arrivals, `contend` (GIL vs memory contention). Smoke-tested on all devices.
- [x] Phase 1 supplement: `runs/2026-10-28_212940_wuklab-NUC16_phase1-supplement/` (findings above).
- [x] Phase 1 writeup (due Nov 4): `paper/phase1_4page/`.
- [x] November follow-up runs completed the [27 whole-stage mappings](results/phase1/coverage_full.csv). Phase 2 then tested reranking pairs grouped by length, including the 15/5 split with 128- or 256-token shapes per branch. The final 18/2 policies use 256-token shapes.

## Paths

Everything is under `/data/project-01/`. Heavy state is gitignored.

| What | Where (relative to project root) | Git | Rule |
|---|---|---|---|
| Code, docs, config | `scripts/`, `paper/`, `results/`, `config.yaml`, `phase2_profile.json`, project Markdown files | yes | normal commits |
| Python venv | `.venv/` | no | recreate in place |
| Model weights / exports | `models/<name>/` | no | append only; delete only with user confirmation |
| Datasets | `datasets/rag-<name>/` | no | append only; rebuild = new version dir |
| Experiment outputs | `runs/<date>_<host>_<name>/` | no | write-once (global run-folder recipe, with `RUN` under `runs/`) |
| HF download cache | `cache/hf/` (`HF_HOME`) | no | safe to delete |
| Throwaway files | `scratch/` | no | safe to delete |

### Artifacts on disk

| Stage | Path (under `models/`) | Source |
|---|---|---|
| S1 embed | `bge_small_en_v15_ov_fp16` (66 MB) | BAAI/bge-small-en-v1.5, `feature-extraction`, CLS pooling |
| S2 rerank | `bge_reranker_base_ov_fp16` (557 MB) | BAAI/bge-reranker-base, `text-classification` |
| S3 generate | `qwen25_1_5b_ov_int4_sym_cw` (870 MB) | Qwen/Qwen2.5-1.5B-Instruct |

Datasets (under `datasets/`): `rag-squad/raw/plain_text/` (SQuAD v1.1 train+dev parquet),
`rag-hotpotqa/raw/distractor/` (HotpotQA distractor dev parquet), `rag-corpus/v1` built by
`scripts/build_corpus.py` (seed 0): **25,880 Wikipedia passages** (all SQuAD
train+dev paragraphs + the 10 paragraphs of each sampled HotpotQA question),
500 SQuAD-dev questions (1 gold pid each), 500 HotpotQA held-out questions
(2 gold pids each). Hashes in `manifest.json`. Rebuild = new version dir, never overwrite.

Models and datasets were moved here from `/data/models` and `/data/datasets`
on 2026-10-27 (same filesystem, plain `mv`; contents unchanged).

### Code layout

| Path | What |
|---|---|
| `config.yaml` | All paths (absolute, all under `/data/project-01`), model names, dataset locations, corpus parameters. Phase 2 reads the routing rules from `phase2_profile.json`. |
| `scripts/build_corpus.py` | Raw SQuAD/HotpotQA → `rag-corpus/<ver>`. Refuses to overwrite. |
| `scripts/rag_common.py` | Shared pipeline code: config loading, static-shape encoders (S1/S2), numpy index, LLM (S3), EM/F1, `new_run_dir()`. The Phase 2 runner supplies its own split reranker. |
| `scripts/placement.py`, `phase2_profile.json` | Workload selector, fixed strategies, split reranker and frozen calibration. |
| `scripts/placement_cohort.py`, `scripts/compare_placement.py`, `scripts/report_placement.py` | Prepare the held-out cohort, run matched trials and regenerate the verification record and result tables from request logs. |
| `results/phase1/`, `results/phase2/` | Whole-stage placement measurements, Phase 2 experiment guide and published comparisons. |
| `paper/final/` | Final report source and PDF. |
| `scripts/build_index.py` | Embeds every corpus passage (`title: text`, seq 256, CLS+L2) → `datasets/<index>/` (`emb.npy`, `pids.npy`, `manifest.json`). Refuses to overwrite. |
| `scripts/harness.py` | `stage S1/S2/S3 [--cold]` sweeps; `e2e --map S1=..,S2=..,S3=.. [--overlap \| --arrival closed --clients N \| --arrival poisson --rate R]`; `contend` (S3 victim vs S2 aggressor, thread or process). JSONL rows with env info, `EXECUTION_DEVICES`, memory peaks, device activity, S1/S2 breakdown; rep −1 = cold. Default `--out` is `scratch/`. |
| `scripts/run_phase1.sh` | Full Phase 1 matrix into a new `runs/<date>_<host>_phase1/` with config, git rev, pip freeze. |
| `scripts/run_s3_rerun.sh` | S3 sweep with a fresh prompt per rep (fixes the prefix-cache issue of the first run). |
| `scripts/run_phase1b.sh` | Phase 1 supplement: monitored stage sweeps, NPU per-prompt compiles, true cold ×3, concurrency, contention; runs the analysis at the end. |
| `scripts/run_phase1c.sh` | Phase 1c: RAG top-N, the remaining mappings, Poisson load sweep. Optional `START_AT=HH:MM`. |
| `scripts/run_phase1d.sh` | Phase 1d: S3-on-NPU mappings with S3 in its own process, plus the in-process control. |
| `scripts/analyze_phase1c.py` | `RUN_DIR [EXTRA_RUN ...]` → `RUN_DIR/analysis/` (coverage, top-N, load tables, `fig_load.png`). |
| `README.md` | Public overview: results, setup, how to run. |
| `scripts/analyze_phase1.py` | `RUN_DIR` → `RUN_DIR/analysis/` (summary.md, CSVs, figures). New sections appear only when a run has the new columns, so old runs still analyze. |
| `progress.md` | Spec requirement checklist: status, evidence, remaining work. |
| `scripts/smoke.py` | Support-matrix smoke test (dummy inputs). |

- Resolve paths in code only through `config.yaml` (`cfg["paths"][...]`, `cfg["python"]`).
  Do not hardcode `/data/...` paths in scripts. Every path in `config.yaml` must
  point inside `/data/project-01/`.
- This directory is a **standalone git repo** (initialized 2026-10-27, branch `main`),
  separate from `edge-ai`. Public remote: `github.com/mao3267/cse291-device-aware-agent-pipeline`.
  The checkout on the lab machine has no remote configured. Use the global commit prefixes
  (`docs:` `scripts:` `configs:` `exp:` `fix:` `chore:` `paper:`), one per commit.
  Local author is set to `chenvincent610 <chenvincent610@gmail.com>`.

## Still in force from the global file

Run folders are write-once · never delete models / datasets / runs without explicit
user confirmation (now meaning the dirs inside this project) · no secrets in files
(use a gitignored `.env`) · commit-prefix and tidiness rules.

## Home-dir cleanup (2026-10-27)

Files an earlier session left in `/home/wuklab` were moved into the project:
`runs/2026-10-27_145900_wuklab-NUC16_smoke-fp32-encoders/` (first support-matrix
smoke test; FP32 encoders, see its README) and
`scratch/home-leftovers-2026-10-27/` (duplicate model exports ~2.1 GB, an older
11,836-passage corpus, old harness code). That scratch folder was deleted on
2026-10-27 with user confirmation (superseded; freed ~2.1 GB).

## Phase 1c and 1d coverage (November 2026)

Phase 1c extended the prompt-size tests to one and eight passages, tested CPU and NPU generation, and swept Poisson loads up to 3 requests/s. Phase 1d reran the affected NPU mappings using the separate-process workaround below. The [combined coverage table](results/phase1/coverage_full.csv) contains all 27 mappings. The [Phase 1 report](paper/phase1_4page/phase1_report.pdf) gives the load and top-N results.

## NPU: two models in one process break (found 2026-11-02)

Phase 1c: any e2e mapping with S3 (LLMPipeline) on the NPU and S1 or S2 also on the NPU failed
with L0 zeMemAllocHost ZE_RESULT_ERROR_INVALID_NULL_HANDLE at the first inference: whichever
NPU model was loaded first is invalidated by the second (either order; two NPU encoders
together are fine; NPU_BYPASS_UMD_CACHING does not help; the Phase 1 code snapshot fails the
same way now, though all-NPU ran on 2026-10-27 -- cause of the change unknown, OpenVINO
2026.4.1 and the NPU driver 1.33.0 (May) are unchanged). Workaround: S3 in its own process
(rag_common.RemoteLLM, harness e2e --s3-process auto|always|never, default auto = when S3=NPU
and S1/S2 also NPU); adds a queue round trip, recorded as ipc_ms. Re-run: scripts/run_phase1d.sh
(START_AT=08:00 on 2026-11-02). Phase 1 all-NPU reference (S3 in-process) is not reproducible.

## Phase 1 report (2026-11-02)

The Phase 1 report is `paper/phase1_4page/phase1_report.{tex,pdf}` (4 pages), built from the 5-page
draft below: it adds recall@3/F1 to the e2e table and the top-N quality result, merges the support and
cost tables, and drops the S1/S2 figure. The 5-page draft is `paper/merged/phase1_report.{tex,pdf}`
(figs in paper/merged/figs/), committed c68b968. It merges Jonas's draft with the first draft (methodology, support matrix, device-preference
table), with numbers checked against the run data; Table 2 and S3 text use P1b. The first draft
`paper/phase1_report.*` and `paper/fig/` were removed in cf32de6 (recoverable from git).
