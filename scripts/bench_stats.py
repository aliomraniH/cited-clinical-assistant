"""Significance and run-to-run comparison for a frontier benchmark run (code only, no model calls).

  python scripts/bench_stats.py --run <run dir> --items <items.jsonl ...> [--prev <earlier run dir>] > stats.md

For each set and task it reports one headline score per contestant with a 95% Wilson interval,
paired exact McNemar tests between every pair of contestants on the same items, scores split by
item writer (hard set), and, with --prev, the change on every summary metric since the earlier run.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path

HEADLINE = {"cited": "decision_correct", "claim": "correct", "triage": "primary_correct"}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[key] = v
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--items", nargs="+", type=Path, required=True)
    ap.add_argument("--prev", type=Path)
    a = ap.parse_args()
    items = {}
    for p in a.items:
        for l in p.read_text().splitlines():
            if l.strip():
                it = json.loads(l)
                items[it["id"]] = it
    grades = [json.loads(l) for l in (a.run / "grades.jsonl").read_text().splitlines() if l.strip()]
    contestants = list(dict.fromkeys(g["contestant"] for g in grades))
    # value[(set, task)][contestant][id] = bool (headline correct; None when not scored, e.g. unanswerable)
    val: dict = defaultdict(lambda: defaultdict(dict))
    writer: dict = {}
    for g in grades:
        it = items.get(g["id"])
        if not it:
            continue
        v = g.get(HEADLINE[it["task"]])
        if v is None or (it["task"] == "cited" and not it.get("answerable", True)):
            continue
        val[(g["set"], it["task"])][g["contestant"]][g["id"]] = bool(v)
        writer[g["id"]] = it.get("writer_model") or it.get("writer") or "-"

    print("## Headline scores with 95% Wilson intervals\n")
    print("Cited = decision correct on answerable items; claim = verdict correct; triage = primary correct.\n")
    print("| Set | Task | n | " + " | ".join(contestants) + " |")
    print("|---|---|---|" + "---|" * len(contestants))
    for (s, t) in sorted(val):
        row = []
        n = 0
        for c in contestants:
            d = val[(s, t)].get(c, {})
            n = max(n, len(d))
            k = sum(d.values())
            lo, hi = wilson(k, len(d))
            row.append(f"{100 * k / len(d):.1f} ({lo:.0f}-{hi:.0f})" if d else "-")
        print(f"| {s} | {t} | {n} | " + " | ".join(row) + " |")

    print("\n## Paired exact McNemar tests (A wins / B wins, p)\n")
    for (s, t) in sorted(val):
        lines = []
        for x, y in itertools.combinations(contestants, 2):
            dx, dy = val[(s, t)].get(x, {}), val[(s, t)].get(y, {})
            ids = dx.keys() & dy.keys()
            b = sum(dx[i] and not dy[i] for i in ids)
            c = sum(dy[i] and not dx[i] for i in ids)
            p = mcnemar_exact(b, c)
            flag = " **significant**" if p < 0.05 else ""
            lines.append(f"- {x} vs {y}: {b}/{c}, p = {p:.3g}{flag}")
        print(f"**{s} / {t}**\n")
        print("\n".join(lines) + "\n")

    hard = [(s, t) for (s, t) in val if s.startswith("hard")]
    if hard:
        print("## Hard set split by item writer (headline %, n)\n")
        print("| Task | Writer | " + " | ".join(contestants) + " |")
        print("|---|---|" + "---|" * len(contestants))
        for (s, t) in sorted(hard):
            ws = sorted({writer[i] for c in contestants for i in val[(s, t)].get(c, {})})
            for w in ws:
                row = []
                for c in contestants:
                    d = {i: v for i, v in val[(s, t)].get(c, {}).items() if writer[i] == w}
                    row.append(f"{100 * sum(d.values()) / len(d):.1f} ({len(d)})" if d else "-")
                print(f"| {t} | {w} | " + " | ".join(row) + " |")

    if a.prev:
        now = json.loads((a.run / "summary.json").read_text())
        old = json.loads((a.prev / "summary.json").read_text())
        print(f"\n## Change since {a.prev.name} (same sets only; old -> new)\n")
        print("| Contestant | Metric | Old | New | Change |")
        print("|---|---|---|---|---|")
        for c in contestants:
            if c not in old:
                continue
            fo = {k: v for k, v in flatten(old[c]).items() if not k.startswith("all.")}
            fn = flatten(now.get(c, {}))
            for k in sorted(fo):
                if k in fn and fo[k] != fn[k] and not k.endswith(".n") and k not in ("missing", "errors"):
                    print(f"| {c} | {k} | {fo[k]} | {fn[k]} | {fn[k] - fo[k]:+.1f} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
