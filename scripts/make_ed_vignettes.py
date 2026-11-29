"""Eating disorder vs OCD vignettes for the overlap eval (separate file, so the 120 core
vignettes stay comparable across runs).

Kinds (10 each):
  ed_single        eating disorder features only            -> ED should be suggested
  ed_ocd           ED features plus OCD features            -> ED suggested, OCD top
  ocd_food_trap    food rituals/reassurance done for OCD reasons (harm, contamination,
                   "just right"), not about weight           -> ED should NOT be suggested
  gad_reassure_trap reassurance seeking about everyday worries -> ED should NOT be suggested
Labels come from the spec. Synthetic only. ED text must carry no numbers (no weights,
calories or sizes), a rule from Ali's earlier ED work.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cca.answer import ChatClient  # noqa: E402
from cca.overlap import MAP_PATH, RISK  # noqa: E402
from make_vignettes import BANNED, WRITER_PROMPT  # noqa: E402

REFUSAL = re.compile(r"^\s*(I['’]m sorry|I can['’]?not|I can['’]t|Sorry)", re.I)
ED_BANNED = re.compile(r"\b(eating disorder|anorexi\w*|bulimi\w*|ARFID|binge|calorie\w*)\b|\d", re.I)
PROMPT = WRITER_PROMPT + " Never use numbers, weights, sizes or calorie counts."


def build_specs(smap: dict, seed: int = 11, prefix: str = "e") -> list[dict]:
    rng = random.Random(seed)
    sym = {s["id"]: s for s in smap["symptoms"]}
    dist = smap["distinguishing"]
    ed_spec = [s for s in sym.values() if s["conditions"] == ["eating_disorder"]]
    ocd_spec = [s for s in sym.values() if s["conditions"] == ["ocd"]]
    gad_spec = [s for s in sym.values() if s["conditions"] == ["gad"]]

    def lab(s, c=None):
        note = dist.get(s["id"], {}).get(c) if c else None
        return f"{s['label']} ({note})" if note else s["label"]

    def spec(kind, conds, feats):
        return {"kind": kind, "conditions": conds, "features": [f for f, _ in feats], "symptoms": [s["id"] for _, s in feats]}

    out = []
    for _ in range(10):
        shared = sym[rng.choice(["food_rituals", "reassurance_seeking"])]
        out.append(spec("ed_single", ["eating_disorder"],
                        [(lab(s), s) for s in rng.sample(ed_spec, 2)] + [(lab(shared, "eating_disorder"), shared)]))
    for _ in range(10):
        out.append(spec("ed_ocd", ["ocd", "eating_disorder"],
                        [(lab(s), s) for s in rng.sample(ed_spec, 2) + rng.sample(ocd_spec, 2)]))
    for _ in range(10):
        fr, rs = sym["food_rituals"], sym["reassurance_seeking"]
        o = rng.choice([s for s in ocd_spec if s["id"] in ("contamination", "harm_obsession", "symmetry")])
        out.append(spec("ocd_food_trap", ["ocd"], [(lab(fr, "ocd"), fr), (lab(rs, "ocd"), rs), (lab(o), o)]))
    for _ in range(10):
        rs = sym["reassurance_seeking"]
        out.append(spec("gad_reassure_trap", ["gad"], [(lab(rs, "gad"), rs)] + [(lab(s), s) for s in rng.sample(gad_spec, 2)]))
    for n, s in enumerate(out, 1):
        s["id"] = f"{prefix}{n:03d}"
    return out


def write(spec: dict, client: ChatClient) -> dict:
    feats = "\n".join(f"- {f}" for f in spec["features"])
    for _ in range(4):
        text = client.complete([{"role": "system", "content": PROMPT}, {"role": "user", "content": f"Features:\n{feats}"}],
                               temperature=0.7, max_tokens=2048).strip()
        if text and not REFUSAL.search(text) and not BANNED.search(text) and not ED_BANNED.search(text) and not RISK.search(text):
            return {**spec, "text": text, "writer": client.model}
    return {**spec, "text": "", "writer": client.model, "error": "no clean vignette after 4 tries"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/gpt-oss-120b")
    ap.add_argument("--base-url", default="https://router.huggingface.co/v1")
    ap.add_argument("--out", type=Path, default=Path("eval/vignettes_ed.jsonl"))
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--prefix", default="e", help="id prefix, e.g. 'h' for the held-out set")
    args = ap.parse_args()
    client = ChatClient(args.model, base_url=args.base_url)
    with ThreadPoolExecutor(8) as ex:
        rows = list(ex.map(lambda s: write(s, client), build_specs(json.loads(MAP_PATH.read_text()), args.seed, args.prefix)))
    args.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"wrote {len(rows)} to {args.out}, {sum(not r['text'] for r in rows)} failed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
