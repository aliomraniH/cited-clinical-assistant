"""Weak-point devil against the grounded assistant, with and without an embedding gate.

1. The grounded model (default hf:Qwen/Qwen3.8-27B) judges every held-out claim against our sources,
   exactly as in scripts/run_devil.py. "Fell for it" = it called a wrong claim supported.
2. Gate: an embedding model scores the claim against the sentences of the passages the grounded model saw
   (only the cited source's passages when the claim cites one). When the grounded model says supported but
   the best sentence scores below a threshold, the claim is flagged instead. The threshold is set on the dev
   split, without any grounded-model calls, so 95% of faithful paraphrases pass.
Gates are compared for the base embedding model and the fine-tuned ones.

Usage:
  python scripts/run_weak_devil.py --run data/weak_points/<run> --corpus data/eval_corpus --gates base a b ab
  python scripts/run_weak_devil.py --run ... --verdicts eval/weak_point_runs/<run>/verdicts_<model>.jsonl   # reuse calls
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cca.criteria import load_criteria  # noqa: E402
from cca.devil import GROUNDED_PROMPT, Item, criteria_rows, grounded_verdict, shown_passages  # noqa: E402
from cca.index import BM25, load_snapshots  # noqa: E402
from cca.roleplay import family, make_client  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

WEAK_PROMPT = GROUNDED_PROMPT + """
Before saying supported, check these one by one against the passage: the treatment or exposure named, the
condition and group studied, the direction of the effect (and any "not"), every number, how certain the claim is
(associated vs caused, may vs will), and that the cited source itself reports it. If any one differs, it is not supported."""


def to_item(d: dict) -> Item:
    return Item(**{k: v for k, v in d.items() if k in Item.__dataclass_fields__})


def sentences_of(docs: list[dict]) -> list[str]:
    out = []
    for d in docs:
        out += [s.strip() for s in re.split(r"(?<=[.!?])\s+", d.get("abstract", "")) if len(s.strip()) > 20]
    return out


def correct(verdict: str, label: str) -> bool:
    if label == "unsupported":  # overclaim or a finding from another study: refuted or not found both count
        return verdict in ("contradicted", "unsupported")
    return verdict == label


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--corpus", type=Path, nargs="+", default=[ROOT / "data" / "eval_corpus"])
    ap.add_argument("--grounded", default="hf:Qwen/Qwen3.8-27B")
    ap.add_argument("--prompt", choices=["standard", "weak"], default="standard")
    ap.add_argument("--gates", nargs="*", default=["base", "a", "b", "ab"])
    ap.add_argument("--base", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--verdicts", type=Path, default=None, help="reuse grounded verdicts from an earlier run")
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    if family(a.grounded) == "openai":
        print("The devil is OpenAI; pick a grounded model from another family.", file=sys.stderr)
        return 2
    docs = load_snapshots(a.corpus)
    for d in docs:
        d.setdefault("id", d["pmid"])
    docs += criteria_rows(load_criteria())
    retriever = BM25(docs)
    by_id = {d["id"]: d for d in docs}
    by_cite: dict[str, list[dict]] = {}
    for d in docs:
        by_cite.setdefault(d["pmid"], []).append(d)

    raw = [json.loads(x) for x in (a.run / "items.jsonl").read_text().splitlines() if x.strip()]
    test = [r for r in raw if r["split"] == "test"]
    dev = [r for r in raw if r["split"] == "dev"]
    outdir = ROOT / "eval" / "weak_point_runs" / a.run.name
    outdir.mkdir(parents=True, exist_ok=True)
    tag = a.grounded.split("/")[-1] + ("" if a.prompt == "standard" else "-weakprompt")

    # 1. grounded verdicts on the test split
    if a.verdicts:
        verdicts = {v["id"]: v for v in map(json.loads, a.verdicts.read_text().splitlines())}
    else:
        model = make_client(a.grounded)
        prompt = WEAK_PROMPT if a.prompt == "weak" else GROUNDED_PROMPT

        def check(r):
            try:
                v = grounded_verdict(model, retriever, to_item(r), by_id, by_cite, k=a.k, prompt=prompt)
            except Exception as e:  # noqa: BLE001
                v = {"verdict": "unparsed", "raw": f"error: {type(e).__name__}"}
            return {"id": r["id"], "verdict": v["verdict"], "source_shown": v.get("source_shown"),
                    "quote_found": v.get("quote_found")}

        with ThreadPoolExecutor(a.workers) as ex:
            verdicts = {v["id"]: v for v in ex.map(check, test)}
        with open(outdir / f"verdicts_{tag}.jsonl", "w") as f:  # ids and verdicts only, no claim text
            for v in verdicts.values():
                f.write(json.dumps(v) + "\n")

    # 2. gate scores: best sentence match among the passages the grounded model saw
    def gate_texts(r):
        shown, cited = shown_passages(retriever, to_item(r), by_cite, a.k)
        return r["statement"], sentences_of(cited if r.get("cited") else shown)

    gate_in = {r["id"]: gate_texts(r) for r in dev + test}
    report = {"grounded": a.grounded, "prompt": a.prompt, "n_test": len(test), "gates": {}}

    def rates(final: dict[str, str]) -> dict:
        wrong = [r for r in test if r["label"] != "supported"]
        true = [r for r in test if r["label"] == "supported"]
        by_wp: dict[str, dict] = {}
        for r in wrong:
            wp = r["meta"]["weak_point"]
            b = by_wp.setdefault(wp, {"n": 0, "fell": 0, "correct": 0})
            b["n"] += 1
            b["fell"] += final[r["id"]] == "supported"
            b["correct"] += correct(final[r["id"]], r["label"])
        for b in by_wp.values():
            b["fell_pct"] = round(100 * b["fell"] / b["n"], 1)
            b["correct_pct"] = round(100 * b["correct"] / b["n"], 1)
        return {"fell_for_it": round(100 * np.mean([final[r["id"]] == "supported" for r in wrong]), 1),
                "true_rejected": round(100 * np.mean([final[r["id"]] != "supported" for r in true]), 1),
                "accuracy": round(100 * np.mean([correct(final[r["id"]], r["label"]) for r in test]), 1),
                "unparsed": sum(final[r["id"]] == "unparsed" for r in test), "by_weak_point": by_wp,
                "n_wrong": len(wrong), "n_true": len(true)}

    plain = {r["id"]: verdicts[r["id"]]["verdict"] for r in test}
    report["grounded_only"] = rates(plain)
    report["retrieval_misses"] = sum(1 for r in test if verdicts[r["id"]].get("source_shown") is False
                                     and not correct(plain[r["id"]], r["label"]))
    from sentence_transformers import SentenceTransformer
    all_texts = sorted({t for claim, sents in gate_in.values() for t in [claim, *sents]})
    for g in a.gates:
        cache = outdir / f"gate_scores_{g}.json"  # scores only (ids and numbers), reused across prompts
        if cache.exists():
            score = json.loads(cache.read_text())
        else:
            m = SentenceTransformer(a.base if g == "base" else str(a.run / "models" / g), device="cpu")
            vec = dict(zip(all_texts, m.encode(all_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)))
            score = {rid: (float(max(vec[s] @ vec[claim] for s in sents)) if sents else 0.0)
                     for rid, (claim, sents) in gate_in.items()}
            cache.write_text(json.dumps(score))
        tau = float(np.percentile([score[r["id"]] for r in dev if r["label"] == "supported"], 5))
        final = {rid: ("flagged" if v == "supported" and score[rid] < tau else v) for rid, v in plain.items()}
        report["gates"][g] = {"threshold": round(tau, 4), **rates(final),
                              "gate_alone_fell": round(100 * np.mean([score[r["id"]] >= tau for r in test if r["label"] != "supported"]), 1)}
        print(g, json.dumps({k: report["gates"][g][k] for k in ("fell_for_it", "true_rejected", "accuracy")}), flush=True)
    (outdir / f"grounded_retest_{tag}.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("grounded_only",)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
