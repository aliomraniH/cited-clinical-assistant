"""Eating disorder vs OCD check per embedder: pick the match cutoff on the ED dev set, report the
held-out set at that cutoff and at the default 0.7. Needs PR #10 (scripts/run_ed_eval.py and the
cached Qwen3.5-9B phrases in eval/overlap_runs/). Run from the repo root:
  python scripts/tune_ed_cutoff.py sapbert BAAI/bge-small-en-v1.5 data/weak_points/<run>/models/a_sym
"""

import json, sys
from pathlib import Path
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
from cca.overlap import OverlapAgent, Params, SapBERTEmbedder, STEmbedder
from run_ed_eval import BASELINE, grade
out = {}
for name in sys.argv[1:]:
    emb = SapBERTEmbedder() if name == "sapbert" else STEmbedder(name)
    res = {}
    for split, vfile in (("dev", "eval/vignettes_ed.jsonl"), ("heldout", "eval/vignettes_ed_heldout.jsonl")):
        rows = [json.loads(l) for l in Path(vfile).read_text().splitlines() if l.strip()]
        ph = json.loads(Path(f"eval/overlap_runs/phrases_{Path(vfile).stem}_Qwen_Qwen3.5-9B.json").read_text())
        t2i = {v["text"]: v["id"] for v in rows}
        agent = OverlapAgent(emb, params=BASELINE, extractor=lambda t: ph[t2i[t]])
        res[split] = {}
        for c in (0.6, 0.625, 0.65, 0.675, 0.7, 0.725, 0.75, 0.775, 0.8):
            agent.params = Params(**{**vars(BASELINE), "cutoff": c})
            g = grade(rows, [agent.analyze(v["text"]) for v in rows])
            res[split][c] = {"f1": g["ed_f1"], "p": g["ed_precision_pct"], "r": g["ed_recall_pct"],
                             "trap": g["by_kind"]["ocd_food_trap"]["ed_suggested"], "worry": g["by_kind"]["gad_reassure_trap"]["ed_suggested"]}
    best = max(res["dev"], key=lambda c: (res["dev"][c]["f1"], -abs(c - 0.7)))
    out[name.split("/")[-1]] = {"cutoff_from_dev": best, "dev": res["dev"][best], "heldout": res["heldout"][best],
                                "heldout_at_0.7": res["heldout"][0.7]}
    print(name.split("/")[-1], json.dumps(out[name.split("/")[-1]]))
Path("eval/weak_point_runs").mkdir(parents=True, exist_ok=True)
Path("eval/weak_point_runs/ed_cutoff_tuning.json").write_text(json.dumps(out, indent=1))
