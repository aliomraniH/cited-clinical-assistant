"""Turn the Synthetic Item Writer's database export into benchmark items.

Export first (ArtifactData list of collection "items" with out_dir), then:
  python scripts/collect_synthetic.py <export_dir>/items /mnt/project-files/benchmark/synthetic_fable52/items.jsonl
Only items written by claude-fable-5-2 (model_applied true) are kept; others are counted and dropped.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path


def main() -> int:
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    rows, dropped = [], Counter()
    for f in sorted(src.glob("*.json")):
        doc = json.loads(f.read_text())
        d = doc.get("data", doc)
        if not d.get("model_applied"):
            dropped["not_fable"] += 1
            continue
        it = dict(d["item"])
        it.update(id=f"syn-{f.stem}", task=d["task"], set="synthetic_fable52", batch=d["batch"],
                  writer=d["model_requested"], writer_route=d.get("route", "artifact"), spec_version=d["spec_version"], generated_at=d["generated_at"])
        if it["task"] == "cited":
            it.setdefault("passage_labels", None)
        rows.append(it)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(len(rows), dict(Counter(r["task"] for r in rows)), "dropped", dict(dropped))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
