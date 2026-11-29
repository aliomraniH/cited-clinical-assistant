"""Primary / secondary eval across all conditions on the core vignettes (and any other set).

Before = the overlap agent alone (primary = top core condition; surfaced = top, alert
conditions and 'consider' suggestions). After = triage.py. Reports dev (odd ids) and
test (even ids) separately; cue lists were written before looking at test.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cca.overlap import OverlapAgent, SapBERTEmbedder  # noqa: E402
from run_ed_eval import BASELINE  # noqa: E402


def old(r):
    s = set(r.alert_conditions) | set(r.consider) | ({r.top} if r.top else set())
    return r.top, s, set()


def new(r):
    t = r.triage
    strong = ({t["primary"]} if t["primary"] else set()) | set(t["co_occurring"])
    return t["primary"], strong | set(t["check_also"]), set(t["check_also"])


def grade(rows, results, view) -> dict:
    def pct(xs):
        return round(100 * sum(xs) / len(xs), 1) if xs else None
    prim, both, extra_strong, extra_any, ref = [], [], [], [], []
    for v, r in zip(rows, results):
        p, surfaced, chk = view(r)
        labels = set(v["conditions"])
        if v["kind"] == "comorbid":
            prim.append(p in labels)
            both.append(labels <= surfaced)
        else:
            prim.append(p == v["conditions"][0])
            others = surfaced - labels
            extra_any.append(bool(others))
            extra_strong.append(bool(others - chk))
        if view is new:
            ref.append(all(any(r.triage["referrals"]) for _ in [0]) if surfaced else True)
    out = {"primary_correct_pct": pct(prim), "comorbid_both_surfaced_pct": pct(both),
           "single_extra_condition_any_pct": pct(extra_any), "single_extra_condition_strong_pct": pct(extra_strong)}
    if ref:
        out["referral_note_when_surfaced_pct"] = pct(ref)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vignettes", type=Path, default=Path("eval/vignettes.jsonl"))
    ap.add_argument("--phrases", type=Path, default=Path("eval/overlap_runs/phrases_Qwen_Qwen3.5-9B.json"))
    ap.add_argument("--out", type=Path, default=Path("eval/overlap_runs"))
    args = ap.parse_args()
    rows = [json.loads(l) for l in args.vignettes.read_text().splitlines() if l.strip()]
    phrases = json.loads(args.phrases.read_text())
    t2i = {v["text"]: v["id"] for v in rows}
    agent = OverlapAgent(SapBERTEmbedder(), params=BASELINE, extractor=lambda t: phrases[t2i[t]])
    results = [agent.analyze(v["text"]) for v in rows]
    split = {"dev": lambda v: int(v["id"][1:]) % 2 == 1, "test": lambda v: int(v["id"][1:]) % 2 == 0}
    summary = {"run_id": time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + f"-triage-{args.vignettes.stem}", "params": vars(BASELINE)}
    for name, f in split.items():
        rs = [(v, r) for v, r in zip(rows, results) if f(v)]
        summary[name] = {"before": grade([v for v, _ in rs], [r for _, r in rs], old),
                         "after": grade([v for v, _ in rs], [r for _, r in rs], new)}
    d = args.out / summary["run_id"]
    d.mkdir(parents=True)
    (d / "summary.json").write_text(json.dumps(summary, indent=2))
    with open(d / "items.jsonl", "w") as fh:
        for v, r in zip(rows, results):
            fh.write(json.dumps({"id": v["id"], "kind": v["kind"], "conditions": v["conditions"], "top": r.top,
                                 "alert_conditions": r.alert_conditions, "consider": r.consider, "triage": r.triage}) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
