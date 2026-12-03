"""Run the frozen Phase 2 placement or a fixed comparator on the same pipeline."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
from pathlib import Path
from time import perf_counter, perf_counter_ns
from types import SimpleNamespace

PROFILE = Path(__file__).resolve().parents[1] / "phase2_profile.json"
LONG = "2-long-fixed-boundary"
SHORT = "2-short-fixed-raw"
PACKED = "4-short-packed"
ADAPTIVE = "5-short-adaptive-raw"
OFFLOAD = {SHORT: 2, LONG: 2, PACKED: 4, ADAPTIVE: 5, "8-short-fixed-raw": 8, "10-short-fixed-raw": 10}


class SplitReranker:
    """Score the same 20 passages on resident GPU and NPU models, in parallel."""

    def __init__(self, strategy, profile, pool, model_factory):
        start = perf_counter()
        self.strategy = strategy
        self.calibration = profile["boundary_calibration"]
        self.positions = profile["packed_slots"] if strategy == PACKED else None
        self.count = OFFLOAD[strategy]
        self.pool = pool

        def load(device, batch, seq=256):
            model = model_factory(device, batch=batch, seq=seq)
            reported = model.exec_devices
            devices = [reported] if isinstance(reported, str) else list(reported)
            if not any(str(d).split(".")[0] == device for d in devices):
                raise RuntimeError(f"Requested {device}, got {model.exec_devices}")
            model.score("warmup", ["test"] * batch)
            self.exec_devices.extend(devices)
            return model

        self.exec_devices = []
        lengths = [256, 128] if strategy == ADAPTIVE else [256]
        width = profile["packed_width"] if self.positions else self.count
        self.gpu = {s: load("GPU", 20 - self.count, s) for s in lengths}
        self.npu = {s: load("NPU", width, s) for s in lengths}
        self.recheck = load("GPU", 2) if strategy == LONG else None
        self.exec_devices = sorted(set(self.exec_devices))
        self.load_s = perf_counter() - start

    def score(self, query, passages):
        import numpy as np

        if len(passages) != 20:
            raise ValueError("The Phase 2 profile requires 20 candidate passages")
        inputs = self.gpu[256].tok([query] * 20, passages, max_length=256, padding="max_length",
                              truncation="only_second", return_tensors="np")
        lengths = inputs["attention_mask"].sum(axis=1)
        order = np.argsort(lengths, kind="stable")
        if self.strategy == LONG:
            gpu_ids, npu_ids = order[:-2], order[-2:]
        else:
            gpu_ids, npu_ids = order[self.count:], order[:self.count]

        def infer(model, indices):
            # The GPU recheck may have one real passage in a static batch of two.
            padded = indices
            if len(indices) < model.batch:
                padded = np.pad(indices, (0, model.batch - len(indices)), mode="edge")
            batch = {name: inputs[name][padded, :model.seq] for name in model.names}
            return model.infer(batch)[:len(indices), 0].astype(float)

        scores = np.empty(20)
        def width(ids):
            return 128 if self.strategy == ADAPTIVE and max(lengths[ids]) <= 128 else 256

        def offload():
            model = self.npu[width(npu_ids)]
            if self.positions is None:
                return infer(model, npu_ids)
            layout = np.full(model.batch, npu_ids[0])
            layout[self.positions] = npu_ids
            return infer(model, layout)[self.positions]

        future = self.pool.submit(offload)
        scores[gpu_ids] = infer(self.gpu[width(gpu_ids)], gpu_ids)
        scores[npu_ids] = future.result()
        if self.recheck is not None:
            cal = self.calibration
            scores[npu_ids] = cal["slope"] * scores[npu_ids] + cal["intercept"]
            cutoff = np.sort(scores)[-3]
            near = npu_ids[np.abs(scores[npu_ids] - cutoff) <= cal["radius"]]
            if len(near):
                scores[near] = infer(self.recheck, near)
        if not np.isfinite(scores).all():
            raise ValueError("Reranker returned a non-finite score")
        return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", required=True, choices=["sequential", "two-client", "bursty"])
    parser.add_argument("--strategy", choices=["policy", "gpu", *OFFLOAD], default="policy")
    parser.add_argument("--rate", type=float, help="offered requests/s for bursty traffic")
    parser.add_argument("--split", choices=["dev", "eval"], default="dev")
    parser.add_argument("--cohort", type=Path, help="fresh HotpotQA supplement from placement_cohort.py")
    parser.add_argument("--offset", type=int, default=0, help="skip questions before choosing the fixed subset")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1, help="paired question order and arrival seed")
    parser.add_argument("--out", type=Path, help="new JSONL file for one trial")
    parser.add_argument("--show", action="store_true", help="print the deployment decision without loading models")
    a = parser.parse_args()
    if a.scenario == "bursty" and not (a.rate and 0 < a.rate < float("inf")):
        parser.error("bursty traffic requires a finite positive --rate")
    if a.scenario != "bursty" and a.rate is not None:
        parser.error("--rate is only used with bursty traffic")
    if a.n < 1 or a.seed < 0 or a.offset < 0:
        parser.error("--n must be positive and --seed and --offset nonnegative")
    if not a.show and a.out is None:
        parser.error("provide --out for a trial, or --show for the decision only")

    profile = json.loads(PROFILE.read_text())
    start = perf_counter_ns()
    strategy = a.strategy
    if strategy == "policy":
        strategy = profile["bursty_default"] if a.scenario == "bursty" else profile["frozen_policy"][a.scenario]
    lookup_ns = perf_counter_ns() - start
    meta = dict(scenario=a.scenario, requested_strategy=a.strategy, chosen_strategy=strategy,
                profile=profile["source_run"], selection_ns=lookup_ns, seed=a.seed)
    if a.show:
        print(json.dumps(meta))
        return

    import numpy as np
    import harness
    from rag_common import Reranker, load_questions

    index_factory = None
    if a.cohort:
        if a.split != "eval":
            parser.error("--cohort requires --split eval")
        from placement_cohort import cohort_index, read_rows
        questions = read_rows(a.cohort / "questions.jsonl")
        index_factory = lambda: cohort_index(a.cohort)
    else:
        questions = load_questions(a.split)
    questions = questions[a.offset:]
    meta.update(offset=a.offset, cohort=a.cohort.name if a.cohort else a.split)
    if a.n > len(questions):
        parser.error(f"{a.split} contains only {len(questions)} questions")
    # Choose the same subset in every round, then vary its order with the seed.
    questions = [questions[i] for i in np.random.default_rng(a.seed + 1129).permutation(a.n)]
    s2 = "GPU" if strategy == "gpu" else "GPU+NPU"
    args = SimpleNamespace(map=f"S1=GPU,S2={s2},S3=GPU", cands=20, topn=3, split=a.split,
                           n=a.n, round=a.seed, seed=a.seed, overlap=False, s3_process="never",
                           max_prompt_len=1024, clients=2 if a.scenario == "two-client" else 1,
                           rate=a.rate, arrival={"sequential": None, "two-client": "closed", "bursty": "poisson"}[a.scenario])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x") as out, ExitStack() as resources:
        def create(device, batch, seq):
            if strategy == "gpu":
                start = perf_counter()
                model = Reranker(device, batch=batch, seq=seq)
                model.score("warmup", ["test"] * batch)
                model.load_s = perf_counter() - start
                return model
            pool = resources.enter_context(ThreadPoolExecutor(max_workers=1))
            return SplitReranker(strategy, profile, pool, Reranker)

        def emit(row):
            out.write(json.dumps({**row, **meta}) + "\n")
            out.flush()

        harness.e2e(args, emit, reranker_factory=create, questions=questions,
                    index_factory=index_factory, trace_ranking=True)


if __name__ == "__main__":
    main()
