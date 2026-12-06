# December 2 placement comparison

The development sweep selected **5-short-adaptive-raw** as the best fixed strategy across four equally weighted workloads. Selection used 56 trials on 60 SQuAD questions. The held-out comparison used 60 trials and 6,000 requests on the same 100 new HotpotQA questions, with three order and arrival seeds.

Each table entry compares two separately executed end-to-end runs on the same workload. Tail latency and throughput changes are the mean of three paired seed-level percentage changes. Positive recall and F1 differences favor the policy. Negative latency differences mean faster responses.

| Workload | Policy reranking | Policy p95 change | Policy throughput change | Recall change | Answer F1 change |
|---|---|---:|---:|---:|---:|
| One client | 18 GPU / 2 longest NPU, GPU recheck | +0.5% | +4.4% | +6.0 pp | +4.3 pp |
| Two clients | 18 GPU / 2 shortest NPU | +0.1% | +4.3% | +6.0 pp | +3.8 pp |
| Poisson, 1 request/s | All-iGPU | -2.2% | -0.0% | +6.0 pp | +3.8 pp |
| Poisson, 2.5 requests/s | All-iGPU | +4.6% | +0.8% | +6.0 pp | +3.8 pp |

Equal-weight mean changes relative to the frozen fixed strategy were +0.75% in p95 response time and +2.38% in throughput.

## Absolute measurements

p95 pools the responses from the three seeds. Throughput is the mean over trials. Memory is maximum sampled process RSS. Setup and policy lookup precede measured arrivals.

| Workload | Requested strategy | p95 (ms) | Requests/s | Recall@3 | Answer F1 | Max RSS (GiB) |
|---|---|---:|---:|---:|---:|---:|
| One client | gpu | 609.6 | 2.475 | 0.815 | 0.312 | 2.05 |
| One client | 2-short-fixed-raw | 601.7 | 2.507 | 0.815 | 0.312 | 3.01 |
| One client | 2-long-fixed-boundary | 614.8 | 2.486 | 0.815 | 0.316 | 3.43 |
| One client | policy | 608.2 | 2.503 | 0.815 | 0.316 | 3.40 |
| One client | 5-short-adaptive-raw | 604.8 | 2.398 | 0.755 | 0.274 | 4.38 |
| Two clients | gpu | 1132.1 | 2.651 | 0.815 | 0.312 | 2.11 |
| Two clients | 2-short-fixed-raw | 1121.5 | 2.690 | 0.815 | 0.312 | 3.13 |
| Two clients | 2-long-fixed-boundary | 1124.9 | 2.706 | 0.815 | 0.316 | 3.55 |
| Two clients | policy | 1126.3 | 2.691 | 0.815 | 0.312 | 3.16 |
| Two clients | 5-short-adaptive-raw | 1124.5 | 2.581 | 0.755 | 0.274 | 4.43 |
| Poisson, 1 request/s | gpu | 1294.1 | 1.012 | 0.815 | 0.312 | 2.11 |
| Poisson, 1 request/s | 2-short-fixed-raw | 1255.6 | 1.012 | 0.815 | 0.312 | 3.14 |
| Poisson, 1 request/s | 2-long-fixed-boundary | 1264.9 | 1.012 | 0.815 | 0.316 | 3.55 |
| Poisson, 1 request/s | policy | 1290.2 | 1.012 | 0.815 | 0.312 | 2.11 |
| Poisson, 1 request/s | 5-short-adaptive-raw | 1303.6 | 1.012 | 0.755 | 0.274 | 4.43 |
| Poisson, 2.5 requests/s | gpu | 7146.9 | 2.429 | 0.815 | 0.312 | 2.11 |
| Poisson, 2.5 requests/s | 2-short-fixed-raw | 6823.5 | 2.443 | 0.815 | 0.312 | 3.15 |
| Poisson, 2.5 requests/s | 2-long-fixed-boundary | 6491.1 | 2.447 | 0.815 | 0.316 | 3.54 |
| Poisson, 2.5 requests/s | policy | 7212.5 | 2.426 | 0.815 | 0.312 | 2.11 |
| Poisson, 2.5 requests/s | 5-short-adaptive-raw | 6294.2 | 2.406 | 0.755 | 0.274 | 4.40 |

The per-round timing changes, top-three agreement and paired 95% quality intervals are in [the comparison table](dec02-policy-comparisons.csv). Bootstrap intervals resample unique questions. The [grouped measurements](dec02-groups.csv) include setup and lookup times, and [the frozen baseline](dec02-fixed-baseline.json) includes development eligibility and scores.

All matched conditions passed the checks for question IDs, order, and retrieved candidates. The reported timings apply to warm requests on this NUC, using the specified traffic mix and 20 rerank candidates.
