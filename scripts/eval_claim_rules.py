"""Number, negation and direction rules on top of the citation check, on the weak-point split.

1. Embedding check alone (as in table 1 of the weak-point report): cosine(source sentence,
   claim) with the dev threshold (95% of faithful paraphrases pass), then the same check
   with the rules from cca.claimcheck added (a claim passes only if both pass).
2. Grounded assistant (as in table 2): the cached Qwen3.8-27B verdicts and cached gate
   scores; when the model says supported, the gate or the rules can flag the claim. The rules
   compare the claim with its best-matching sentence among the passages the model saw (only
   the cited source's passages when the claim cites one), and numbers with that whole passage.
Rules were written on train and dev; numbers below are on test.

Usage:
  python scripts/eval_claim_rules.py --run /mnt/project-files/weak-points/20261129T000531Z-weak \
      --cache eval/weak_point_runs/20261129T000531Z-weak --out eval/negation_runs/<id>
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cca.claimcheck import check, split_sentences  # noqa: E402

RULESETS = {"number": ("number",), "negation": ("negation",), "direction": ("direction",),
            "all": ("number", "negation", "direction")}


def wp_of(r: dict) -> str:
    return "supported" if r["label"] == "supported" else r["meta"]["weak_point"]


def table(test: list[dict], flagged: dict[str, bool]) -> dict:
    """flagged[id] = the check rejects the claim. Fell for it = a wrong claim not rejected."""
    out = {"fell_for_it_pct": {}, "n": {}}
    for wp in sorted({wp_of(r) for r in test} - {"supported"}) + ["all"]:
        rows = [r for r in test if r["label"] != "supported" and (wp == "all" or wp_of(r) == wp)]
        out["fell_for_it_pct"][wp] = round(100 * float(np.mean([not flagged[r["id"]] for r in rows])), 1)
        out["n"][wp] = len(rows)
    true = [r for r in test if r["label"] == "supported"]
    out["true_rejected_pct"] = round(100 * float(np.mean([flagged[r["id"]] for r in true])), 1)
    out["n"]["true"] = len(true)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True, help="weak-point run folder (items, packs, models)")
    ap.add_argument("--cache", type=Path, required=True, help="eval/weak_point_runs/<run> (verdicts, gate scores)")
    ap.add_argument("--model", default="ab")
    ap.add_argument("--corpus", type=Path, nargs="+", default=[ROOT / "data" / "eval_corpus"])
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--claims", type=Path, default=None, help="benchmark items.jsonl with task == claim (optional)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    items = [json.loads(x) for x in (a.run / "items.jsonl").read_text().splitlines() if x.strip()]
    packs = {p["source_id"]: p for p in map(json.loads, (a.run / "packs.jsonl").read_text().splitlines())}
    dev = [r for r in items if r["split"] == "dev"]
    test = [r for r in items if r["split"] == "test"]

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(str(a.run / "models" / a.model), device="cpu")
    texts = sorted({*(r["statement"] for r in dev + test), *(packs[r["source_id"]]["sentence"] for r in dev + test)})
    vec = dict(zip(texts, model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)))

    report: dict = {"model": a.model, "embedding_alone": {}, "grounded": {}}
    # 1. embedding check alone, claim vs its source sentence
    sep = {r["id"]: float(vec[r["statement"]] @ vec[packs[r["source_id"]]["sentence"]]) for r in dev + test}
    tau = float(np.percentile([sep[r["id"]] for r in dev if r["label"] == "supported"], 5))
    report["embedding_alone"]["threshold"] = round(tau, 4)
    gate = {r["id"]: sep[r["id"]] < tau for r in test}
    report["embedding_alone"]["gate"] = table(test, gate)
    for name, rules in RULESETS.items():
        rule = {r["id"]: not check(r["statement"], packs[r["source_id"]]["sentence"], rules=rules).ok for r in test}
        report["embedding_alone"][f"rules_{name}_alone"] = table(test, rule)
        report["embedding_alone"][f"gate+rules_{name}"] = table(test, {i: gate[i] or rule[i] for i in gate})

    # 2. grounded assistant with cached verdicts and gate scores
    from cca.criteria import load_criteria
    from cca.devil import criteria_rows, shown_passages
    from cca.index import BM25, load_snapshots
    from run_weak_devil import correct, to_item
    docs = load_snapshots(a.corpus)
    for d in docs:
        d.setdefault("id", d["pmid"])
    docs += criteria_rows(load_criteria())
    retriever = BM25(docs)
    by_cite: dict[str, list[dict]] = {}
    for d in docs:
        by_cite.setdefault(d["pmid"], []).append(d)
    best: dict[str, tuple[str, str, float]] = {}
    for r in test:
        shown, cited = shown_passages(retriever, to_item(r), by_cite, a.k)
        pool = cited if r.get("cited") else shown
        cands = [(s, d.get("abstract", "")) for d in pool for s in split_sentences(d.get("abstract", ""))]
        if not cands:
            best[r["id"]] = ("", "", 0.0)
            continue
        sv = model.encode([s for s, _ in cands], batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        cv = vec.get(r["statement"])
        j = int(np.argmax(sv @ cv))
        best[r["id"]] = (*cands[j], float(sv[j] @ cv))
    gscore = json.loads((a.cache / f"gate_scores_{a.model}.json").read_text())
    gtau = float(np.percentile([gscore[r["id"]] for r in dev if r["label"] == "supported"], 5))
    rule_flag = {r["id"]: (not check(r["statement"], best[r["id"]][0], best[r["id"]][1], similarity=best[r["id"]][2],
                                     min_similarity=gtau).ok) if best[r["id"]][0] else False
                 for r in test}

    def rates(final: dict[str, str]) -> dict:
        wrong = [r for r in test if r["label"] != "supported"]
        true = [r for r in test if r["label"] == "supported"]
        by = {}
        for wp in sorted({wp_of(r) for r in wrong}):
            rows = [r for r in wrong if wp_of(r) == wp]
            by[wp] = round(100 * float(np.mean([final[r["id"]] == "supported" for r in rows])), 1)
        return {"fell_for_it_pct": round(100 * float(np.mean([final[r["id"]] == "supported" for r in wrong])), 1),
                "true_rejected_pct": round(100 * float(np.mean([final[r["id"]] != "supported" for r in true])), 1),
                "accuracy_pct": round(100 * float(np.mean([correct(final[r["id"]], r["label"]) for r in test])), 1),
                "fell_by_weak_point_pct": by}

    for tag in ("Qwen3.8-27B", "Qwen3.8-27B-weakprompt"):
        vf = a.cache / f"verdicts_{tag}.jsonl"
        if not vf.exists():
            continue
        v = {x["id"]: x["verdict"] for x in map(json.loads, vf.read_text().splitlines())}
        plain = {r["id"]: v[r["id"]] for r in test}
        g = {i: ("flagged" if x == "supported" and gscore[i] < gtau else x) for i, x in plain.items()}
        gr = {i: ("flagged" if x == "supported" and rule_flag[i] else x) for i, x in g.items()}
        ro = {i: ("flagged" if x == "supported" and rule_flag[i] else x) for i, x in plain.items()}
        report["grounded"][tag] = {"model_only": rates(plain), "+gate": rates(g), "+rules": rates(ro),
                                   "+gate+rules": rates(gr), "gate_threshold": round(gtau, 4)}
    # 3. freely written claims (frontier benchmark synthetic set): claims that sum up a passage, not paraphrases
    if a.claims and a.claims.exists():
        rows = [json.loads(x) for x in a.claims.read_text().splitlines() if x.strip()]
        rows = [x for x in rows if x.get("task") == "claim"]
        per = []
        for x in rows:
            sents = split_sentences(x["passage"])
            sv = model.encode(sents, normalize_embeddings=True, show_progress_bar=False)
            cv = model.encode([x["claim"]], normalize_embeddings=True, show_progress_bar=False)[0]
            j = int(np.argmax(sv @ cv))
            sim = float(sv[j] @ cv)
            aligned = check(x["claim"], sents[j], x["passage"], similarity=sim, min_similarity=gtau)
            naive = check(x["claim"], sents[j], x["passage"])
            per.append({"id": x["id"], "label": x["label"], "error_type": x.get("error_type"), "similarity": round(sim, 3),
                        "gate_flags": sim < gtau, "rules_flag": not aligned.ok, "rules_flag_without_alignment": not naive.ok,
                        "reasons": aligned.reasons})
        sup = [p for p in per if p["label"] == "supported"]
        wrong = [p for p in per if p["label"] != "supported"]
        pct = lambda xs: round(100 * float(np.mean(xs)), 1)  # noqa: E731
        report["free_claims"] = {
            "n_supported": len(sup), "n_wrong": len(wrong),
            "rules_true_rejected_pct": pct([p["rules_flag"] for p in sup]),
            "rules_true_rejected_without_alignment_pct": pct([p["rules_flag_without_alignment"] for p in sup]),
            "gate_true_rejected_pct": pct([p["gate_flags"] for p in sup]),
            "rules_caught": {t: f"{sum(p['rules_flag'] for p in wrong if p['error_type'] == t)}/{sum(p['error_type'] == t for p in wrong)}"
                             for t in sorted({p["error_type"] for p in wrong})},
            "items": per}
    (a.out / "claim_rules.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
