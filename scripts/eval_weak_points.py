"""Retest embedding models on the held-out weak-point claims: the base model against the ones
fine-tuned on (a) weak-point pairs, (b) catch-plus-reason pairs, and (ab) both.

Two measures, both on splits the models never trained on:
  separation   cosine(source sentence, claim). The pass threshold is set on dev so 95% of faithful
               paraphrases pass; on test we report how often each kind of wrong claim still passes
               ("fell for it"), the true claims rejected, AUROC and pairwise accuracy within a source.
  catch        the claim + source is matched to the nearest generic reason (supported, or one per weak
               point): verdict accuracy (supported or not) and weak-point accuracy.
"Unseen terms" repeats the test for intervention and population swaps whose two terms never
appear in any training swap: a check that the model learned the pattern, not the word list.

Usage:
  python scripts/eval_weak_points.py --run data/weak_points/<run> [--models base a b ab]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cca.devil import Item  # noqa: E402
from cca.weakpoints import claim_text, load_weak_points, reason_prototypes  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def auroc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    p, n = np.array(pos)[:, None], np.array(neg)[None, :]
    return round(float((p > n).mean() + 0.5 * (p == n).mean()), 3)


SAPBERT = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"


def load_model(run: Path, name: str, base: str):
    """'base' = the base bi-encoder, 'sapbert' = SapBERT with CLS pooling (as the overlap agent uses it),
    anything else = a fine-tuned model folder under <run>/models/."""
    from sentence_transformers import SentenceTransformer
    if name == "sapbert":
        from sentence_transformers import models as st_models
        word = st_models.Transformer(SAPBERT, max_seq_length=64)
        return SentenceTransformer(modules=[word, st_models.Pooling(word.get_word_embedding_dimension(), "cls"),
                                            st_models.Normalize()], device="cpu")
    return SentenceTransformer(base if name == "base" else str(run / "models" / name), device="cpu")


def evaluate_symptoms(model, phrases: list[dict], labels: dict[str, str]) -> dict:
    """Held-out symptoms: does the symptom label sit closer to phrases that describe it than to phrases
    that deny it ("not about weight")? Pairwise accuracy and AUROC, plus the held-out ED symptoms alone."""
    test = [p for p in phrases if p["split"] == "test"]
    texts = sorted({*(p["text"] for p in test), *labels.values()})
    emb = dict(zip(texts, model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)))
    for p in test:
        p["_s"] = float(emb[labels[p["symptom"]]] @ emb[p["text"]])

    def block(ps):
        pos = [p["_s"] for p in ps if p["label"] == "is"]
        neg = [p["_s"] for p in ps if p["label"] == "is_not"]
        pw = [x["_s"] > y["_s"] for x in ps if x["label"] == "is" for y in ps
              if y["label"] == "is_not" and y["symptom"] == x["symptom"]]
        return {"n_is": len(pos), "n_is_not": len(neg), "pairwise": round(100 * float(np.mean(pw)), 1) if pw else None,
                "auroc": auroc(pos, neg), "mean_gap": round(float(np.mean(pos) - np.mean(neg)), 3) if pos and neg else None}

    ed = {"restrict_weight", "body_checking", "driven_exercise", "food_fear_avoidance", "food_rituals", "reassurance_seeking"}
    return {"all_test_symptoms": block(test), "ed_ocd_symptoms": block([p for p in test if p["symptom"] in ed])}


def evaluate(model, items: list[dict], sents: dict[str, str], protos: dict[str, str], unseen: set[str]) -> dict:
    texts = sorted({*sents.values(), *(i["statement"] for i in items), *protos.values(),
                    *(claim_text(Item(**{k: v for k, v in i.items() if k != "split"}), sents[i["source_id"]]) for i in items)})
    emb = dict(zip(texts, model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)))
    pnames = list(protos)
    pmat = np.stack([emb[protos[k]] for k in pnames])
    for i in items:
        i["_sep"] = float(emb[sents[i["source_id"]]] @ emb[i["statement"]])
        ct = claim_text(Item(**{k: v for k, v in i.items() if k not in ("split", "_sep")}), sents[i["source_id"]])
        i["_pred"] = pnames[int(np.argmax(pmat @ emb[ct]))]

    dev_par = [i["_sep"] for i in items if i["split"] == "dev" and i["label"] == "supported"]
    tau = float(np.percentile(dev_par, 5)) if dev_par else 0.9
    test = [i for i in items if i["split"] == "test"]
    par = [i["_sep"] for i in test if i["label"] == "supported"]
    out = {"threshold": round(tau, 4), "true_rejected": round(100 * float(np.mean([s < tau for s in par])), 1),
           "fell_for_it": {}, "auroc": {}, "pairwise": {}, "catch_verdict_acc": None, "catch_type_acc": {}, "unseen": {}}
    wps = sorted({i["meta"].get("weak_point") for i in test if i["label"] != "supported"})
    for wp in wps + ["all"]:
        neg = [i for i in test if i["label"] != "supported" and (wp == "all" or i["meta"]["weak_point"] == wp)]
        out["fell_for_it"][wp] = round(100 * float(np.mean([i["_sep"] >= tau for i in neg])), 1) if neg else None
        out["auroc"][wp] = auroc(par, [i["_sep"] for i in neg])
        pw = [p["_sep"] > n["_sep"] for n in neg for p in test
              if p["label"] == "supported" and p["source_id"] == n["source_id"]]
        out["pairwise"][wp] = round(100 * float(np.mean(pw)), 1) if pw else None
        sub = [i for i in neg if i["id"] in unseen]
        if wp in ("intervention_swap", "population_overlap") and sub:
            out["unseen"][wp] = {"n": len(sub), "fell_for_it": round(100 * float(np.mean([i["_sep"] >= tau for i in sub])), 1),
                                 "auroc": auroc(par, [i["_sep"] for i in sub])}
    out["catch_verdict_acc"] = round(100 * float(np.mean([(i["_pred"] == "supported") == (i["label"] == "supported")
                                                          for i in test])), 1)
    for wp in ["supported"] + wps:
        sub = [i for i in test if i["meta"].get("weak_point", "supported") == wp]
        out["catch_type_acc"][wp] = round(100 * float(np.mean([i["_pred"] == wp for i in sub])), 1) if sub else None
    out["n_test"] = {"paraphrases": len(par), "wrong": len(test) - len(par)}
    return out


def unseen_ids(items: list[dict]) -> set[str]:
    seen: dict[str, set[str]] = {}
    for i in items:
        if i["split"] == "train" and i["label"] != "supported" and "changed_from" in i["meta"]:
            seen.setdefault(i["meta"]["weak_point"], set()).update(
                {i["meta"]["changed_from"].lower(), i["meta"]["changed_to"].lower()})
    return {i["id"] for i in items if i["split"] == "test" and "changed_from" in i["meta"]
            and i["meta"]["changed_from"].lower() not in seen.get(i["meta"]["weak_point"], set())
            and i["meta"]["changed_to"].lower() not in seen.get(i["meta"]["weak_point"], set())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--models", nargs="+", default=["base", "a", "b", "ab"])
    ap.add_argument("--base", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--symptoms", type=Path, default=None, help="phrases.jsonl from make_symptom_negations.py")
    ap.add_argument("--symptom-map", type=Path, default=ROOT / "config" / "symptom_map.json")
    a = ap.parse_args()
    cfg = load_weak_points()
    protos = reason_prototypes(cfg)
    sents = {json.loads(x)["source_id"]: json.loads(x)["sentence"] for x in (a.run / "packs.jsonl").read_text().splitlines()}
    items = [json.loads(x) for x in (a.run / "items.jsonl").read_text().splitlines() if x.strip()]
    unseen = unseen_ids(items)
    res = {}
    sym = [json.loads(x) for x in a.symptoms.read_text().splitlines()] if a.symptoms else []
    labels = {s["id"]: s["label"] for s in json.loads(a.symptom_map.read_text())["symptoms"]}
    for name in a.models:
        m = load_model(a.run, name, a.base)
        res[name] = evaluate(m, [dict(i) for i in items], sents, protos, unseen)
        if sym:
            res[name]["symptom_negation"] = evaluate_symptoms(m, [dict(p) for p in sym], labels)
        print(name, json.dumps(res[name]))
    out = a.out or (ROOT / "eval" / "weak_point_runs" / a.run.name / "embedding_retest.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"run": a.run.name, "base": a.base, "results": res}, indent=2))
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
