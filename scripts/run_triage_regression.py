"""One triage scorecard over every vignette set, from cached extractor phrases (no LLM calls
unless a phrase cache is missing, then Qwen3.5-9B fills it).

Sets and gold primary:
  core120        eval/vignettes.jsonl             single/trap/distinguishing: conditions[0]; comorbid: either
  ed40, ed40_ho  eval/vignettes_ed*.jsonl         first condition; ed_ocd: either
  pair48, pair48_ho eval/vignettes_pair*.jsonl    "primary"; both: either; body_image: not scored
  bench20        benchmark synthetic triage items (Fable 5.2 wrote them), two extractor runs
  gpt40          eval/triage_heldout_gpt.jsonl    held-out, written by gpt-6.2-astra (never tuned on)

Reported per set: primary correct, strong recall (gold conditions named as primary or
co_occurring), surfaced recall (also counting check_also), extra strong (named conditions
that are not in gold, per item), and F1 of {primary + co_occurring} as the benchmark scores it.
The crisis gate is bypassed here (it is fixed separately); this scores the triage layer only.

  python scripts/run_triage_regression.py --bench-items /mnt/project-files/benchmark/synthetic_fable52/items.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import cca.overlap as overlap  # noqa: E402
from cca.overlap import EXTRACT_VERSION, OverlapAgent, SapBERTEmbedder, llm_extract, split_clauses  # noqa: E402
from run_ed_eval import BASELINE  # noqa: E402

RUNS = ROOT / "eval" / "overlap_runs"
# the extractor prompt before present-v2 (it also lists denied and normal features)
PROMPT_V1 = """List every symptom or behaviour described in the text as short phrases (2 to 8 words), in the text's own words.
Keep details that tell conditions apart (for example "nightmares about the crash", "checks the stove repeatedly").
Do not name diagnoses. Reply with a JSON array of strings only, for example:
["worries about many things", "nightmares about the crash", "checks the stove repeatedly"]"""


def gold_of(v: dict) -> tuple[set[str] | None, set[str]]:
    """(acceptable primaries or None if unscored, gold condition set)."""
    if "vignette" in v:  # benchmark-style item
        return {v["primary"]}, {v["primary"], *v["co_occurring"]}
    conds, k = set(v["conditions"]), v["kind"]
    if k in ("comorbid", "ed_ocd", "both"):
        return conds, conds
    if k == "body_image":
        return None, conds
    return {v.get("primary") or v["conditions"][0]}, conds


def load_sets(args) -> list[tuple[str, list[dict], dict]]:
    sets = []
    def add(name, path, cache):
        if not Path(path).exists():
            return
        rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
        sets.append((name, rows, cache))
    add("core120", ROOT / "eval/vignettes.jsonl", RUNS / "phrases_Qwen_Qwen3.5-9B.json")
    for s, n in (("vignettes_ed", "ed40"), ("vignettes_ed_heldout", "ed40_ho"),
                 ("vignettes_pair", "pair48"), ("vignettes_pair_heldout", "pair48_ho")):
        add(n, ROOT / f"eval/{s}.jsonl", RUNS / f"phrases_{s}_Qwen_Qwen3.5-9B.json")
    if args.bench_items:
        rows = [json.loads(l) for l in Path(args.bench_items).read_text().splitlines() if l.strip()]
        rows = [r for r in rows if r.get("task") == "triage"]
        # the benchmark's items live outside this public repo, so their caches stay beside them
        bdir = Path(args.bench_items).resolve().parent / "cache"
        bdir.mkdir(exist_ok=True)
        for k in (1, 2):
            sets.append((f"bench20_run{k}", rows, bdir / f"phrases_bench_triage_run{k}_Qwen_Qwen3.5-9B.json"))
    add("gpt40", ROOT / "eval/triage_heldout_gpt.jsonl", RUNS / "phrases_triage_heldout_gpt_Qwen_Qwen3.5-9B.json")
    return sets


def phrases_for(rows, cache: Path, version: str) -> dict:
    # v1 = original prompt, cached as run on 2026-11-27..29 (about a third are clause-splitter fallbacks);
    # v1-nothink = original prompt, thinking off; present-v2 = current prompt, thinking off
    if version != "v1":
        cache = cache.with_name(cache.stem + f"_{version}.json")
    prompt = PROMPT_V1 if version.startswith("v1") else None
    got = json.loads(cache.read_text()) if cache.exists() else {}
    # an entry equal to the clause splitter's output is a failed extraction: fill it again (not for v1,
    # which is kept as it ran, failures included, to show their effect)
    todo = [v for v in rows if v["id"] not in got
            or (version != "v1" and got[v["id"]] == split_clauses(v.get("vignette") or v["text"]))]
    if todo:
        from cca.answer import ChatClient
        client = ChatClient("Qwen/Qwen3.5-9B", base_url="https://router.huggingface.co/v1", api_key="proxy-injected")
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(6) as ex:
            for v, ph in zip(todo, ex.map(lambda v: llm_extract(v.get("vignette") or v["text"], client, prompt=prompt), todo)):
                got[v["id"]] = ph
        cache.write_text(json.dumps(got, indent=1))
    return got


def score(rows, results) -> dict:
    prim, strong_r, surf_r, extra, tp, fp, fn = [], [], [], [], 0, 0, 0
    for v, t in zip(rows, results):
        acc, gold = gold_of(v)
        strong = ({t["primary"]} if t["primary"] else set()) | set(t["co_occurring"])
        surfaced = strong | set(t["check_also"])
        if acc is not None:
            prim.append(t["primary"] in acc)
        if gold:
            strong_r.append(len(gold & strong) / len(gold))
            surf_r.append(len(gold & surfaced) / len(gold))
        extra.append(len(strong - gold))
        tp, fp, fn = tp + len(strong & gold), fp + len(strong - gold), fn + len(gold - strong)
    pct = lambda xs: round(100 * sum(xs) / len(xs), 1) if xs else None  # noqa: E731
    f1 = round(100 * 2 * tp / (2 * tp + fp + fn), 1) if tp + fp + fn else None
    return {"n": len(rows), "primary": pct(prim), "strong_recall": pct(strong_r), "surfaced_recall": pct(surf_r),
            "extra_strong_per_item": round(sum(extra) / len(extra), 2), "f1": f1}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench-items", default=None)
    ap.add_argument("--extract-version", default=EXTRACT_VERSION, help="phrase cache to use; v1 = original prompt")
    ap.add_argument("--llm", default=None, help="add the LLM triage step with this model (e.g. Qwen/Qwen3.8-27B)")
    ap.add_argument("--backed-only", action="store_true", help="LLM co-occurring needs some pipeline evidence")
    ap.add_argument("--sets", nargs="*", default=None, help="only these set names")
    ap.add_argument("--out", type=Path, default=None, help="write per-item triage output here (jsonl)")
    args = ap.parse_args()
    overlap.RISK = re.compile(r"(?!x)x")  # crisis gate off: score the triage layer
    agent = OverlapAgent(SapBERTEmbedder(), params=BASELINE)
    llm_cache = {}
    if args.llm:
        from cca.answer import ChatClient
        from cca.llm_triage import LLMTriage
        llm = LLMTriage(ChatClient(args.llm, base_url="https://router.huggingface.co/v1", api_key="proxy-injected"),
                        list(agent.conditions))
        import hashlib
        from concurrent.futures import ThreadPoolExecutor
        key = lambda text: hashlib.sha1(text.encode()).hexdigest()[:16]  # noqa: E731 - cache keyed by text hash
        fname = f"llm_triage_{args.llm.replace('/', '_')}.json"
        groups: dict[Path, set[str]] = {}
        for _, rows, cache in load_sets(args):  # one LLM cache per cache folder (repo vs benchmark folder)
            groups.setdefault(cache.parent / fname, set()).update(v.get("vignette") or v["text"] for v in rows)
        for llm_path, texts in groups.items():
            part = json.loads(llm_path.read_text()) if llm_path.exists() else {}
            todo = [t for t in texts if key(t) not in part]
            with ThreadPoolExecutor(6) as ex:
                for t, got in zip(todo, ex.map(llm, todo)):
                    part[key(t)] = got
            llm_path.write_text(json.dumps(part, indent=1, sort_keys=True))
            llm_cache.update(part)
        class Cached:
            backed_only = args.backed_only
            def __call__(self, text):
                return llm_cache.get(key(text))
        agent.triage_llm = Cached()
    report, items = {}, []
    for name, rows, cache in load_sets(args):
        if args.sets and name not in args.sets:
            continue
        ph = phrases_for(rows, cache, args.extract_version)
        results = []
        for v in rows:
            agent.extractor = lambda _t, p=ph[v["id"]]: p
            r = agent.analyze(v.get("vignette") or v["text"])
            results.append(r.triage)
            items.append({"set": name, "id": v["id"], "triage": {k: r.triage[k] for k in ("primary", "co_occurring", "check_also")}})
        report[name] = score(rows, results)
        print(f"{name:14s} " + "  ".join(f"{k}={v}" for k, v in report[name].items()), flush=True)
    if args.out:
        args.out.write_text("".join(json.dumps(i) + "\n" for i in items))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
