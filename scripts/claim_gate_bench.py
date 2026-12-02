"""Embedding claim gate on a benchmark claim set (code only; reuses graded verdicts, no LLM calls).

Gate rule, as in run_weak_devil.py: score = best cosine between the claim and any sentence of the
passage; a claim the model marked "supported" is overruled to "not_supported" when score < threshold.
Thresholds are frozen from the weak-point run (5th percentile of dev paraphrase scores), so nothing
is tuned on this set. An embedder without a frozen threshold (SapBERT) reports AUROC only, plus the
result at the threshold that rejects the same share of true claims as the base model's gate.

  python scripts/claim_gate_bench.py --items <claim items.jsonl> --grades <run>/grades.jsonl \
      --contestant ours --models <weak-point models dir> --out <dir>
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cca.claimcheck import split_sentences  # noqa: E402

FROZEN = {"base": 0.9161, "a_sym": 0.9159, "ab": 0.908}  # eval/weak_point_runs/20261129T000531Z-weak


def auroc(pos, neg):
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return round(wins / (len(pos) * len(neg)), 3)


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def encoder(name: str, models: Path):
    if name == "sapbert":
        from cca.overlap import SapBERTEmbedder
        e = SapBERTEmbedder()
        e.tok.model_max_length = 256
        return lambda xs: e.encode(xs)
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("BAAI/bge-small-en-v1.5" if name == "base" else str(models / name), device="cpu")
    return lambda xs: m.encode(xs, normalize_embeddings=True, batch_size=64, show_progress_bar=False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--grades", type=Path, required=True)
    ap.add_argument("--contestant", default="ours")
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--gates", nargs="*", default=["base", "sapbert", "a_sym", "ab"])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    items = [json.loads(l) for l in a.items.read_text().splitlines() if l.strip()]
    items = [i for i in items if i["task"] == "claim"]
    verdict = {g["id"]: g.get("label") for g in map(json.loads, a.grades.read_text().splitlines())
               if g["contestant"] == a.contestant}
    a.out.mkdir(parents=True, exist_ok=True)

    def rates(final):
        wrong = [i for i in items if i["label"] != "supported"]
        true = [i for i in items if i["label"] == "supported"]
        by = {}
        for i in wrong:
            t = i.get("error_type") or "-"
            b = by.setdefault(t, [0, 0])
            b[0] += 1
            b[1] += final[i["id"]] == "supported"
        return {"accuracy": round(100 * np.mean([(final[i["id"]] == "supported") == (i["label"] == "supported") for i in items]), 1),
                "wrong_accepted": round(100 * np.mean([final[i["id"]] == "supported" for i in wrong]), 1),
                "true_rejected": round(100 * np.mean([final[i["id"]] != "supported" for i in true]), 1),
                "wrong_accepted_by_type": {k: f"{v[1]}/{v[0]}" for k, v in sorted(by.items())},
                "n_wrong": len(wrong), "n_true": len(true)}

    plain = {i["id"]: verdict.get(i["id"]) or "unparsed" for i in items}
    report = {"contestant": a.contestant, "n": len(items), "model_only": rates(plain), "gates": {}}
    base_true_rej = None
    for name in a.gates:
        enc = encoder(name, a.models)
        score = {}
        for i in items:
            sents = split_sentences(i["passage"]) or [i["passage"]]
            v = enc([i["claim"], *sents])
            score[i["id"]] = float(np.max(v[1:] @ v[0]))
        true = [score[i["id"]] for i in items if i["label"] == "supported"]
        wrong = [score[i["id"]] for i in items if i["label"] != "supported"]
        tau, how = FROZEN.get(name), "frozen from weak-point run"
        if tau is None and base_true_rej is not None:
            tau, how = float(np.percentile(true, base_true_rej)), f"matched to base gate's {base_true_rej}% true rejected"
        g = {"auroc": auroc(true, wrong), "threshold": tau and round(tau, 4), "threshold_source": how}
        if tau is not None:
            g["gate_alone"] = {"wrong_passed": round(100 * np.mean([s >= tau for s in wrong]), 1),
                               "true_rejected": round(100 * np.mean([s < tau for s in true]), 1)}
            final = {k: ("not_supported" if v == "supported" and score[k] < tau else v) for k, v in plain.items()}
            g["with_model"] = rates(final)
            ok = lambda f, i: (f[i["id"]] == "supported") == (i["label"] == "supported")  # noqa: E731
            b = sum(ok(plain, i) and not ok(final, i) for i in items)
            c = sum(ok(final, i) and not ok(plain, i) for i in items)
            g["vs_model_only"] = {"model_only_wins": b, "gated_wins": c, "p": round(mcnemar(b, c), 4)}
            if name == "base":
                base_true_rej = g["gate_alone"]["true_rejected"]
        report["gates"][name] = g
        (a.out / f"gate_scores_{name}.json").write_text(json.dumps(score))
        print(name, json.dumps(g), flush=True)
    (a.out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report["model_only"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
