"""Eating disorder / OCD primary-vs-both vignettes, plus body-image boundary cases.

Kinds (n each, default 8):
  ed_primary     ED features; food rules and reassurance are about weight      -> primary ED
  ocd_primary    OCD features; food rules and reassurance are about harm/order -> primary OCD
  ed_plus_ocd    ED features plus ONE OCD feature                               -> primary ED, check OCD
  ocd_plus_ed    OCD features plus ONE ED feature                               -> primary OCD, check ED
  both           clear features of each                                         -> both
  body_image     perceived flaw in appearance, not weight                       -> boundary, no ED
Labels come from the spec. Synthetic only, no numbers in the text.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cca.answer import ChatClient  # noqa: E402
from cca.overlap import MAP_PATH  # noqa: E402
from make_ed_vignettes import write  # noqa: E402

BODY_IMAGE = [
    "preoccupied with a perceived flaw in the nose, skin or hair that others barely notice",
    "checks the perceived flaw in mirrors many times a day",
    "asks others again and again whether the flaw is noticeable",
    "the concern is about how one feature looks, not about weight or body size",
    "avoids photos and social events because of the perceived flaw",
]


def build_specs(smap: dict, n: int = 8, seed: int = 31, prefix: str = "p") -> list[dict]:
    rng = random.Random(seed)
    sym = {s["id"]: s for s in smap["symptoms"]}
    dist = smap["distinguishing"]
    ed = [s for s in sym.values() if s["conditions"] == ["eating_disorder"] and s["id"] != "food_fear_avoidance"]
    ocd = [sym[i] for i in ("contamination", "harm_obsession", "symmetry", "checking", "washing")]

    def lab(s, c=None):
        note = dist.get(s["id"], {}).get(c) if c else None
        return f"{s['label']} ({note})" if note else s["label"]

    def spec(kind, conds, primary, feats):
        return {"kind": kind, "conditions": conds, "primary": primary, "features": feats}

    fr, rs = sym["food_rituals"], sym["reassurance_seeking"]
    out = []
    for _ in range(n):
        out.append(spec("ed_primary", ["eating_disorder"], "eating_disorder",
                        [lab(s) for s in rng.sample(ed, 2)] + [lab(fr, "eating_disorder"), lab(rs, "eating_disorder")]))
    for _ in range(n):
        out.append(spec("ocd_primary", ["ocd"], "ocd", [lab(s) for s in rng.sample(ocd, 2)] + [lab(fr, "ocd"), lab(rs, "ocd")]))
    for _ in range(n):
        out.append(spec("ed_plus_ocd", ["eating_disorder", "ocd"], "eating_disorder",
                        [lab(s) for s in rng.sample(ed, 3)] + [lab(rng.choice(ocd))]))
    for _ in range(n):
        out.append(spec("ocd_plus_ed", ["ocd", "eating_disorder"], "ocd",
                        [lab(s) for s in rng.sample(ocd, 3)] + [lab(rng.choice(ed))]))
    for _ in range(n):
        out.append(spec("both", ["eating_disorder", "ocd"], None, [lab(s) for s in rng.sample(ed, 2) + rng.sample(ocd, 2)]))
    for _ in range(n):
        out.append(spec("body_image", [], None, rng.sample(BODY_IMAGE, 3)))
    for i, s in enumerate(out, 1):
        s["id"] = f"{prefix}{i:03d}"
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/gpt-oss-120b")
    ap.add_argument("--base-url", default="https://router.huggingface.co/v1")
    ap.add_argument("--out", type=Path, default=Path("eval/vignettes_pair.jsonl"))
    ap.add_argument("--seed", type=int, default=31)
    ap.add_argument("--prefix", default="p")
    ap.add_argument("--n", type=int, default=8)
    args = ap.parse_args()
    client = ChatClient(args.model, base_url=args.base_url)
    specs = build_specs(json.loads(MAP_PATH.read_text()), args.n, args.seed, args.prefix)
    with ThreadPoolExecutor(8) as ex:
        rows = list(ex.map(lambda s: write(s, client), specs))
    args.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"wrote {len(rows)} to {args.out}, {sum(not r['text'] for r in rows)} failed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
