"""Prepare a disjoint HotpotQA cohort and a read-only supplement to the base index."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from rag_common import CFG, DATASETS, Embedder, Index, load_passages, load_questions, passage_text


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def cohort_index(path):
    index = Index()
    passages = read_rows(path / "passages.jsonl")
    extra = np.load(path / "extra.npy")
    if len(passages) != len(extra):
        raise ValueError("Passage and embedding counts differ")
    index.pids = np.concatenate([index.pids, [p["pid"] for p in passages]])
    if len(np.unique(index.pids)) != len(index.pids):
        raise ValueError("Duplicate passage IDs")
    index.emb = np.concatenate([index.emb, extra])
    index.text.update({p["pid"]: passage_text(p) for p in passages})
    return index


def main():
    import pandas as pd

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--exclude", type=Path, required=True, action="append",
                        help="previous questions JSONL or CSV with a qid column, repeatable")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2911202)
    a = parser.parse_args()
    prior = load_questions("eval")
    previous_ids = set()
    for path in a.exclude:
        if path.suffix == ".csv":
            with path.open() as f:
                previous_ids.update(r["qid"] for r in csv.DictReader(f))
        else:
            prior.extend(read_rows(path))
    normalized = lambda q: " ".join(q.casefold().split())
    used_ids = {q["qid"] for q in prior}
    used_text = {normalized(q["question"]) for q in prior}
    raw = pd.read_parquet(DATASETS / CFG["datasets"]["hotpot_raw"] / "validation-00000-of-00001.parquet")
    previous = raw[raw.id.isin(previous_ids)]
    if set(previous.id) != previous_ids:
        raise ValueError("One or more exclusion IDs are missing from HotpotQA")
    used_ids.update(previous_ids)
    used_text.update(normalized(q) for q in previous.question)
    raw["normalized"] = raw.question.map(normalized)
    eligible = raw[~raw.id.isin(used_ids) & ~raw.normalized.isin(used_text)].drop_duplicates("normalized")
    existing = load_passages()
    by_text = {(p["title"], p["text"]): p["pid"] for p in existing}
    next_id = max(p["pid"] for p in existing) + 1
    extra, questions = [], []
    for r in eligible.sample(n=a.n, random_state=a.seed).itertuples():
        ids = {}
        for title, sentences in zip(r.context["title"], r.context["sentences"]):
            text = "".join(sentences)
            if (title, text) not in by_text:
                by_text[title, text] = next_id
                extra.append(dict(pid=next_id, title=title, text=text))
                next_id += 1
            ids[title] = by_text[title, text]
        gold = sorted({ids[t] for t in r.supporting_facts["title"]})
        assert gold and r.id not in used_ids and normalized(r.question) not in used_text
        questions.append(dict(qid=r.id, question=r.question, answers=[r.answer], gold_pids=gold))
    assert len({q["qid"] for q in questions}) == a.n
    a.out.mkdir(parents=True, exist_ok=False)
    encoder = Embedder("GPU", batch=32, seq=256)
    parts = [encoder.embed([passage_text(p) for p in extra[i:i+32]]) for i in range(0, len(extra), 32)]
    if parts:
        matrix = np.concatenate(parts).astype(np.float32)
    else:
        matrix = np.empty((0, Index().emb.shape[1]), dtype=np.float32)
    np.save(a.out / "extra.npy", matrix)
    for name, rows in [("questions", questions), ("passages", extra)]:
        (a.out / (name + ".jsonl")).write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(questions)} new questions, {len(used_ids)} prior IDs excluded, "
          f"{len(extra)} new passages, {len(existing) + len(extra)} total passages")


if __name__ == "__main__":
    main()
