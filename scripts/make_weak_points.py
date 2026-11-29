"""Build the weak-point devil set: true paraphrases and wrong claims aimed at our known weak points,
each with a label and reason fixed by code, split by source passage into train / dev / test.

Usage:
  python scripts/make_weak_points.py --corpus data/eval_corpus --packs 260 --devil openai:gpt-5.5

Writes data/weak_points/<run>/ (gitignored, quarantined: wrong claims never reach the index):
  packs.jsonl     source sentence per pack, with its split
  items.jsonl     every claim with label, weak point, reason, origin (code or devil), split
  pairs_a.jsonl   (a) weak-point triplets: source, faithful paraphrase, wrong claim
  pairs_b.jsonl   (b) catch-plus-reason triplets: claim + source, reason for its verdict, a wrong reason
  stats.json      counts by weak point, origin and split, and what was dropped
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cca.index import BM25, load_snapshots  # noqa: E402
from cca.roleplay import make_client  # noqa: E402
from cca.weakpoints import (code_items, devil_weak_items, find_terms, load_weak_points, make_pairs,  # noqa: E402
                            pick_result_sentence, split_of, true_elsewhere_item)

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, nargs="+", default=[ROOT / "data" / "eval_corpus"])
    ap.add_argument("--packs", type=int, default=260)
    ap.add_argument("--devil", default="openai:gpt-5.5", help="'none' builds code items only")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "weak_points")
    a = ap.parse_args()

    cfg = load_weak_points()
    rng = random.Random(a.seed)
    docs = load_snapshots(a.corpus)
    for d in docs:
        d.setdefault("id", d["pmid"])
    retriever = BM25(docs)
    treat = cfg["treatment_groups"]

    # Half the packs must name a listed treatment: swapped treatments were the pilot's weakest point.
    pool = docs[:]
    rng.shuffle(pool)
    packs, with_treat = [], 0
    for d in pool:
        s = pick_result_sentence(d.get("abstract", ""), rng, need_term=treat)
        if not s:
            continue
        has_t = any(find_terms(s, g) for g in treat.values())
        if not has_t and len(packs) - with_treat >= a.packs // 2:
            continue
        packs.append((d, s))
        with_treat += has_t
        if len(packs) >= a.packs:
            break

    devil = None if a.devil == "none" else make_client(a.devil)

    def build(arg):
        i, (d, s) = arg
        pid = f"w{i:03d}"
        r = random.Random(f"{a.seed}-{pid}")
        its = code_items(pid, d, s, cfg, r)
        te = true_elsewhere_item(pid, d, s, retriever, cfg, r)
        if te:
            its.append(te)
        drops: list[str] = []
        if devil:
            try:
                dv, drops = devil_weak_items(devil, d, s, pid, cfg)
                its += dv
            except Exception as e:  # noqa: BLE001
                drops = [f"devil error: {type(e).__name__}"]
        return its, drops

    items, dropped = [], Counter()
    with ThreadPoolExecutor(a.workers) as ex:
        for its, drops in ex.map(build, enumerate(packs, 1)):
            items += its
            dropped.update(drops)

    run = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-weak"
    out = a.out / run
    out.mkdir(parents=True, exist_ok=True)
    sentences = {d["id"]: s for d, s in packs}
    with open(out / "packs.jsonl", "w") as f:
        for d, s in packs:
            f.write(json.dumps({"source_id": d["id"], "pmid": d["pmid"], "sentence": s, "split": split_of(d["id"])}) + "\n")
    with open(out / "items.jsonl", "w") as f:
        for it in items:
            f.write(json.dumps({**it.to_dict(), "split": split_of(it.source_id)}, ensure_ascii=False) + "\n")
    a_rows, b_rows = make_pairs(items, sentences, cfg, rng)
    for name, rows in (("pairs_a", a_rows), ("pairs_b", b_rows)):
        with open(out / f"{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps({**r, "split": split_of(r["source_id"])}, ensure_ascii=False) + "\n")
    stats = {"run": run, "packs": len(packs), "packs_with_treatment": with_treat, "items": len(items),
             "by_kind": Counter(it.meta.get("weak_point", "supported") for it in items),
             "by_origin": Counter(it.meta.get("origin", "?") for it in items),
             "by_split": Counter(split_of(it.source_id) for it in items),
             "pairs_a": Counter(split_of(r["source_id"]) for r in a_rows),
             "pairs_b": Counter(split_of(r["source_id"]) for r in b_rows),
             "dropped_at_build": dropped, "devil": a.devil}
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
