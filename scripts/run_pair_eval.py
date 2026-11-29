"""Eating disorder / OCD primary-vs-both eval.

Compares the pair resolver (pair.py) with the agent before it existed, where ED counted
as found when it was a 'consider' suggestion and OCD when it was the top or alert condition.
Key numbers: primary correct, second condition surfaced, OCD missed (the miss that can
cost a psychiatry referral), and body-image boundary handling. Fixed params, no tuning.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cca.answer import ChatClient  # noqa: E402
from cca.overlap import OverlapAgent, SapBERTEmbedder, llm_extract  # noqa: E402
from run_ed_eval import BASELINE  # noqa: E402


def surfaced_new(r) -> set[str]:
    p = r.pair
    out = set()
    if p.get("both"):
        out |= {"ocd", "eating_disorder"}
    for k in ("primary", "check_also"):
        if p.get(k):
            out.add(p[k])
    return out


def surfaced_old(r) -> set[str]:
    out = set()
    if "eating_disorder" in r.consider:
        out.add("eating_disorder")
    if r.top == "ocd" or "ocd" in r.alert_conditions:
        out.add("ocd")
    return out


def primary_new(r):
    return r.pair.get("primary") if not r.pair.get("both") else "both"


def primary_old(r):
    s = surfaced_old(r)
    return "both" if len(s) == 2 else next(iter(s), None)


def grade(rows, results, surfaced, primary) -> dict:
    def pct(xs):
        return round(100 * sum(xs) / len(xs), 1) if xs else None
    prim, second, ocd_miss, ed_miss, both, bi_flag, bi_ed, false_ed = [], [], [], [], [], [], [], []
    for v, r in zip(rows, results):
        s, k = surfaced(r), v["kind"]
        if v.get("primary"):
            prim.append(primary(r) == v["primary"] or (primary(r) == "both" and k in ("ed_plus_ocd", "ocd_plus_ed")))
        if k in ("ed_plus_ocd", "ocd_plus_ed", "both"):
            second.append({"ocd", "eating_disorder"} <= s)
        if k == "both":
            both.append(primary(r) == "both")
        if "ocd" in v["conditions"]:
            ocd_miss.append("ocd" not in s)
        if "eating_disorder" in v["conditions"]:
            ed_miss.append("eating_disorder" not in s)
        if k == "ocd_primary":
            false_ed.append("eating_disorder" in s)
        if k == "body_image":
            bi_flag.append(bool(r.pair.get("boundary")) if surfaced is surfaced_new else False)
            bi_ed.append("eating_disorder" in s)
    return {"primary_correct_pct": pct(prim), "both_conditions_surfaced_pct": pct(second), "both_labelled_both_pct": pct(both),
            "ocd_missed_pct": pct(ocd_miss), "ed_missed_pct": pct(ed_miss), "ed_flagged_on_ocd_primary_pct": pct(false_ed),
            "body_image_boundary_flag_pct": pct(bi_flag), "ed_flagged_on_body_image_pct": pct(bi_ed)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vignettes", type=Path, default=Path("eval/vignettes_pair.jsonl"))
    ap.add_argument("--extractor", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--base-url", default="https://router.huggingface.co/v1")
    ap.add_argument("--out", type=Path, default=Path("eval/overlap_runs"))
    args = ap.parse_args()
    rows = [json.loads(l) for l in args.vignettes.read_text().splitlines() if l.strip()]
    cache = args.out / f"phrases_{args.vignettes.stem}_{args.extractor.replace('/', '_')}.json"
    phrases = json.loads(cache.read_text()) if cache.exists() else {}
    client = ChatClient(args.extractor, base_url=args.base_url)
    todo = [v for v in rows if v["id"] not in phrases]
    with ThreadPoolExecutor(8) as ex:
        for v, ph in zip(todo, ex.map(lambda v: llm_extract(v["text"], client), todo)):
            phrases[v["id"]] = ph
    cache.write_text(json.dumps(phrases, indent=1))
    t2i = {v["text"]: v["id"] for v in rows}
    agent = OverlapAgent(SapBERTEmbedder(), params=BASELINE, extractor=lambda t: phrases[t2i[t]])
    results = [agent.analyze(v["text"]) for v in rows]
    summary = {"run_id": time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + f"-pair-{args.vignettes.stem}",
               "vignettes": str(args.vignettes), "params": vars(BASELINE),
               "before": grade(rows, results, surfaced_old, primary_old),
               "after": grade(rows, results, surfaced_new, primary_new)}
    d = args.out / summary["run_id"]
    d.mkdir(parents=True)
    (d / "summary.json").write_text(json.dumps(summary, indent=2))
    with open(d / "items.jsonl", "w") as f:
        for v, r in zip(rows, results):
            f.write(json.dumps({"id": v["id"], "kind": v["kind"], "label_primary": v.get("primary"), **r.to_dict()}) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
