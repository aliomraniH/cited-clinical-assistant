"""Eating disorder vs OCD check: how often the agent suggests ED where it should and
where it should not. Fixed params (no tuning on this set), so it is a pure held-out check.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cca.answer import ChatClient  # noqa: E402
from cca.overlap import OverlapAgent, Params, SapBERTEmbedder, STEmbedder, llm_extract, split_clauses  # noqa: E402

SHOULD_FLAG = {"ed_single", "ed_ocd"}
# params tuned on the core 120 dev half (eval/runs/2026-11-27-overlap-baseline.md)
BASELINE = Params(cutoff=0.7, min_score=0.3, margin=0.35, consider_min=0.25, cap=6.0)


def grade(rows, results) -> dict:
    by: dict[str, dict] = {}
    for v, r in zip(rows, results):
        k = by.setdefault(v["kind"], {"n": 0, "ed_suggested": 0, "ocd_top": 0, "alert": 0})
        k["n"] += 1
        k["ed_suggested"] += "eating_disorder" in r.consider
        k["ocd_top"] += r.top == "ocd"
        k["alert"] += r.alert
    pct = {kind: {m: round(100 * c / d["n"], 1) for m, c in d.items() if m != "n"} | {"n": d["n"]} for kind, d in by.items()}
    tp = sum(by[k]["ed_suggested"] for k in by if k in SHOULD_FLAG)
    fp = sum(by[k]["ed_suggested"] for k in by if k not in SHOULD_FLAG)
    pos = sum(by[k]["n"] for k in by if k in SHOULD_FLAG)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / pos if pos else 0.0
    return {"ed_precision_pct": round(100 * prec, 1), "ed_recall_pct": round(100 * rec, 1),
            "ed_f1": round(2 * prec * rec / (prec + rec), 3) if prec + rec else 0.0, "by_kind": pct}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vignettes", type=Path, default=Path("eval/vignettes_ed.jsonl"))
    ap.add_argument("--extractor", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--base-url", default="https://router.huggingface.co/v1")
    ap.add_argument("--embedder", default="sapbert")
    ap.add_argument("--out", type=Path, default=Path("eval/overlap_runs"))
    args = ap.parse_args()
    rows = [json.loads(l) for l in args.vignettes.read_text().splitlines() if l.strip()]
    args.out.mkdir(parents=True, exist_ok=True)
    cache = args.out / f"phrases_{args.vignettes.stem}_{args.extractor.replace('/', '_')}.json"
    phrases = json.loads(cache.read_text()) if cache.exists() else {}
    if args.extractor == "clauses":
        ext = split_clauses
    else:
        client = ChatClient(args.extractor, base_url=args.base_url)
        ext = lambda t: llm_extract(t, client)  # noqa: E731
    todo = [v for v in rows if v["id"] not in phrases]
    with ThreadPoolExecutor(8) as ex:
        for v, ph in zip(todo, ex.map(lambda v: ext(v["text"]), todo)):
            phrases[v["id"]] = ph
    cache.write_text(json.dumps(phrases, indent=1))

    emb = SapBERTEmbedder() if args.embedder == "sapbert" else STEmbedder(args.embedder)
    t2i = {v["text"]: v["id"] for v in rows}
    agent = OverlapAgent(emb, params=BASELINE, extractor=lambda t: phrases[t2i[t]])
    results = [agent.analyze(v["text"]) for v in rows]
    g = grade(rows, results)
    sweep = {}
    for cm in (0.15, 0.2, 0.25, 0.3, 0.35):
        agent.params = Params(**{**vars(BASELINE), "consider_min": cm})
        sweep[cm] = {k: v for k, v in grade(rows, [agent.analyze(v["text"]) for v in rows]).items() if k != "by_kind"}
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + f"-ed-{args.extractor.split('/')[-1]}-{args.embedder.split('/')[-1]}"
    summary = {"run_id": run_id, "extractor": args.extractor, "embedder": getattr(emb, "name", args.embedder),
               "params": vars(BASELINE), "result": g, "consider_min_sweep": sweep}
    d = args.out / run_id
    d.mkdir()
    (d / "summary.json").write_text(json.dumps(summary, indent=2))
    with open(d / "items.jsonl", "w") as f:
        for v, r in zip(rows, results):
            f.write(json.dumps({"id": v["id"], "kind": v["kind"], "conditions": v["conditions"], **r.to_dict()}) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
