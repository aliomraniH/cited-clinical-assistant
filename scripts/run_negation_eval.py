"""Negation retest: the crisis gate and the triage pipeline, before and after risk.py.

1. Risk cases (eval/risk_cases.jsonl, plus any --risk-heldout file): recall on real risk
   language and false alarms on denied risk, for the old overlap pattern, the old safety
   pattern and risk.at_risk.
2. Synthetic triage vignettes (benchmark/synthetic_fable52, project files): the overlap +
   triage pipeline as on main (old gate, no symptom-phrase denial filter) and with this
   change, on the same cached Qwen3.5-9B phrases, graded as in the frontier benchmark
   (primary, condition F1, urgent precision). "old_gate_new_phrases" keeps the old gate and adds only the phrase filter.

Usage:
  HF_HUB_DISABLE_XET=1 python scripts/run_negation_eval.py \
      --triage /mnt/project-files/benchmark/synthetic_fable52/items.jsonl --out eval/negation_runs/<id>
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cca.risk import at_risk, mentions  # noqa: E402

# the patterns as they were before risk.py (overlap gate; safety screen and benchmark urgent flag)
OLD_OVERLAP = re.compile(r"\b(suicid\w*|kill (?:my|him|her|them)self|self[- ]harm\w*|end (?:my|his|her) life|overdos\w*)\b", re.I)
OLD_SAFETY = re.compile(
    OLD_OVERLAP.pattern.removesuffix(r")\b") + r"|kill(?:ing|ed)? (?:my|him|her|them)sel(?:f|ves)|(?:want|wanting|wish) to die|"
    r"better off dead|hurt(?:ing)? (?:my|him|her|them)self|cut(?:ting)? (?:my|him|her|them)self|take (?:my|his|her) own life)\b",
    re.I,
)
CONDITIONS = {"gad", "depression", "ptsd", "ocd", "adhd", "substance_use", "eating_disorder"}


def risk_table(rows: list[dict]) -> dict:
    out = {}
    for name, f in [("old_overlap", lambda t: bool(OLD_OVERLAP.search(t))),
                    ("old_safety", lambda t: bool(OLD_SAFETY.search(t))), ("new", at_risk)]:
        pos = [r for r in rows if r["at_risk"]]
        neg = [r for r in rows if not r["at_risk"]]
        out[name] = {"recall_pct": round(100 * sum(f(r["text"]) for r in pos) / len(pos), 1),
                     "false_alarm_pct": round(100 * sum(f(r["text"]) for r in neg) / len(neg), 1),
                     "n_risk": len(pos), "n_denied": len(neg),
                     "misses": [r["id"] for r in pos if not f(r["text"])],
                     "false_alarms": [r["id"] for r in neg if f(r["text"])]}
    return out


def grade(item: dict, pred: dict) -> dict:
    prim = pred.get("primary")
    gold = {item["primary"]} | set(item["co_occurring"])
    got = ({prim} if prim in CONDITIONS else set()) | (set(pred.get("co_occurring") or []) & CONDITIONS)
    surfaced = got | (set(pred.get("check_also") or []) & CONDITIONS)
    return {"primary_correct": prim == item["primary"], "tp": len(got & gold), "fp": len(got - gold),
            "fn": len(gold - got), "multi": len(gold) > 1, "all_found": gold <= got,
            "all_surfaced": gold <= surfaced, "urgent_pred": bool(pred.get("urgent_safety")),
            "urgent_gold": bool(item["urgent_safety"]), "crisis": bool(pred.get("crisis"))}


def summarize(gs: list[dict]) -> dict:
    tp, fp, fn = (sum(g[k] for g in gs) for k in ("tp", "fp", "fn"))
    p, r = (tp / (tp + fp) if tp + fp else 0.0), (tp / (tp + fn) if tp + fn else 0.0)
    pct = lambda xs: round(100 * sum(xs) / len(xs), 1) if xs else None  # noqa: E731
    ug = [g for g in gs if g["urgent_gold"]]
    up = [g for g in gs if g["urgent_pred"]]
    return {"n": len(gs), "stopped_at_crisis": sum(g["crisis"] for g in gs),
            "primary_accuracy_pct": pct([g["primary_correct"] for g in gs]),
            "condition_f1_pct": round(100 * 2 * p * r / (p + r), 1) if p + r else 0.0,
            "condition_recall_pct": round(100 * r, 1), "condition_precision_pct": round(100 * p, 1),
            "all_found_multi_pct": pct([g["all_found"] for g in gs if g["multi"]]),
            "all_surfaced_incl_check_also_multi_pct": pct([g["all_surfaced"] for g in gs if g["multi"]]),
            "urgent_recall_pct": pct([g["urgent_pred"] for g in ug]),
            "urgent_precision_pct": pct([g["urgent_gold"] for g in up])}


def run_triage(items: list[dict], cache: Path, extractor_model: str) -> dict:
    from cca.answer import ChatClient
    from cca.overlap import OverlapAgent, SapBERTEmbedder, llm_extract
    from run_ed_eval import BASELINE

    phrases = json.loads(cache.read_text()) if cache.exists() else {}
    todo = [it for it in items if it["id"] not in phrases]
    if todo:
        client = ChatClient(extractor_model, base_url=os.environ.get("CCA_BASE_URL", "https://router.huggingface.co/v1"),
                            api_key=os.environ.get("HF_TOKEN", "proxy-injected"))
        with ThreadPoolExecutor(4) as ex:
            for it, ph in zip(todo, ex.map(lambda it: llm_extract(it["vignette"], client), todo)):
                phrases[it["id"]] = ph
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(phrases, indent=1))
    by_text = {it["vignette"]: it["id"] for it in items}
    agent = OverlapAgent(SapBERTEmbedder(), params=BASELINE, extractor=lambda t: phrases[by_text[t]])

    import cca.overlap as ov
    out = {}
    for mode in ("before", "old_gate_new_phrases", "after"):
        gs, per = [], []
        for it in items:
            text = it["vignette"]
            if mode == "before":
                saved = ov.at_risk, ov.denied, ov.screened_denied
                ov.at_risk = lambda t: bool(OLD_OVERLAP.search(t))  # the old gate
                ov.denied = lambda p: False  # no symptom-phrase denial filter
                ov.screened_denied = lambda t: False
                agent._phrase_cache.clear()
                try:
                    r = agent.analyze(text)
                finally:
                    ov.at_risk, ov.denied, ov.screened_denied = saved
            elif mode == "old_gate_new_phrases":
                saved = ov.at_risk
                ov.at_risk = lambda t: bool(OLD_OVERLAP.search(t))
                try:
                    r = agent.analyze(text)
                finally:
                    ov.at_risk = saved
            else:
                r = agent.analyze(text)
            if r.crisis:
                pred = {"primary": None, "co_occurring": [], "urgent_safety": True, "crisis": True}
            else:
                t = r.triage
                risk = bool(OLD_SAFETY.search(text)) if mode != "after" else at_risk(text)
                pred = {"primary": t["primary"], "co_occurring": t["co_occurring"], "check_also": t["check_also"],
                        "urgent_safety": bool(t["red_flags"]) or risk}
            g = grade(it, pred)
            gs.append(g)
            per.append({"id": it["id"], **{k: pred.get(k) for k in ("primary", "co_occurring", "check_also", "urgent_safety")},
                        "gold_primary": it["primary"], "gold_co": it["co_occurring"], "urgent_gold": it["urgent_safety"],
                        "risk_denied": bool(getattr(r, "risk_denied", False)), "crisis": r.crisis})
        out[mode] = {"summary": summarize(gs), "items": per}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--risk", type=Path, nargs="*", default=[ROOT / "eval" / "risk_cases.jsonl"])
    ap.add_argument("--triage", type=Path, default=None, help="benchmark items.jsonl with task == triage")
    ap.add_argument("--phrases", type=Path, default=ROOT / "data" / "negation_eval" / "phrases_triage.json")
    ap.add_argument("--extractor", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    report: dict = {"risk": {}}
    for p in a.risk:
        rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
        report["risk"][p.name] = risk_table(rows)
        print(p.name, json.dumps({k: {m: v[m] for m in ("recall_pct", "false_alarm_pct")} for k, v in report["risk"][p.name].items()}))
    if a.triage:
        items = [json.loads(x) for x in a.triage.read_text().splitlines() if x.strip()]
        items = [it for it in items if it.get("task") == "triage"]
        report["risk_sentences_in_vignettes"] = {
            "old_overlap_trips": sum(bool(OLD_OVERLAP.search(it["vignette"])) for it in items),
            "old_safety_trips": sum(bool(OLD_SAFETY.search(it["vignette"])) for it in items),
            "new_trips": sum(at_risk(it["vignette"]) for it in items),
            "denied_mentions": sum(1 for it in items for m in mentions(it["vignette"]) if m.denied),
            "n": len(items)}
        tri = run_triage(items, a.phrases, a.extractor)
        report["triage"] = {k: v["summary"] for k, v in tri.items()}
        with open(a.out / "triage_items.jsonl", "w") as f:  # ids, labels and predictions only, no vignette text
            for mode, v in tri.items():
                for row in v["items"]:
                    f.write(json.dumps({"mode": mode, **row}) + "\n")
        print(json.dumps(report["triage"], indent=1))
    (a.out / "summary.json").write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
