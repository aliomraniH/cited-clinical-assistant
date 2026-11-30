"""Write the hard benchmark set with non-Anthropic models, then check every label with a third model family.

Tasks: cited, claim, triage, and triage2 (a harder triage round added after round 1 hit ceiling;
its items have task "triage" and batch ids triage2-bNN).

Writers (alternating by batch, so each task is about half and half):
  openai    gpt-6.2-sol through api.openai.com (not the gpt-6.2-astra contestant itself, same family)
  deepseek  deepseek-ai/DeepSeek-V4-Pro through the Hugging Face router (not a contestant)
Label checker: moonshotai/Kimi-K3.1-Pro (a third family, not a contestant). It sees the item WITH its
gold labels and says agree or disagree. Agreed items go to items.jsonl, the rest to disputed.jsonl.

Each writer call is memoryless: the prompt holds only config/hard_set_spec.json (common rules,
one task spec, one batch hint). No project memory, repo content, eval cases or earlier items.

  python scripts/write_hard_set.py /mnt/project-files/benchmark/hard_nonanthropic_v1
Re-running skips batches that already have a raw file.
"""
from __future__ import annotations

import json
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
SPEC = json.loads((ROOT / "config" / "hard_set_spec.json").read_text())
SET = "hard_nonanthropic_v1"
OPENAI = "https://api.openai.com/v1"
HF = "https://router.huggingface.co/v1"
WRITERS = [("openai", OPENAI, "gpt-6.2-sol"), ("deepseek", HF, "deepseek-ai/DeepSeek-V4-Pro")]
# triage2 was written after the OpenAI account ran out of credits (2026-11-30), so it alternates
# GLM-5.3 (Zhipu, a third non-Anthropic family, not a contestant) with DeepSeek instead.
ALL_WRITERS = {w[0]: w for w in WRITERS + [("glm", HF, "zai-org/GLM-5.3")]}
CHECKER = (HF, "moonshotai/Kimi-K3.1-Pro")
IDS = ["gad", "depression", "ptsd", "ocd", "adhd", "substance_use", "eating_disorder"]
ERR = ["intervention_swap", "population_mismatch", "direction_or_negation", "number_change", "overclaim", "not_in_passage"]
HIDDEN = {"trap", "traps", "subtype", "rationale", "key_cues", "urgent_reason"}


def chat(url: str, model: str, prompt: str, max_tokens: int = 64000) -> tuple[str, str]:
    body = {"model": model, "messages": [{"role": "user", "content": prompt}]}
    body["max_completion_tokens" if url == OPENAI else "max_tokens"] = max_tokens
    for attempt in range(5):
        try:
            r = requests.post(f"{url}/chat/completions", json=body, timeout=600,
                              headers={"Authorization": "Bearer proxy-injected"})
            if r.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(str(r.status_code))
            r.raise_for_status()
            j = r.json()
            return j["choices"][0]["message"].get("content") or "", j.get("model", model)
        except (requests.RequestException, KeyError, ValueError):
            if attempt == 4:
                raise
            time.sleep(5 * 2 ** attempt)
    return "", model


def ok(task: str, o: dict) -> bool:
    s = lambda v: isinstance(v, str) and v.strip() != ""  # noqa: E731
    if task == "cited":
        g = o.get("gold_passages")
        return (s(o.get("question")) and isinstance(o.get("passages"), list) and len(o["passages"]) == 4
                and all(map(s, o["passages"])) and isinstance(o.get("answerable"), bool)
                and o.get("decision") in ("yes", "no", "maybe", "insufficient") and isinstance(g, list)
                and all(isinstance(n, int) and 1 <= n <= 4 for n in g)
                and ((o["decision"] != "insufficient" and bool(g)) if o["answerable"] else (o["decision"] == "insufficient" and not g)))
    if task == "claim":
        return (s(o.get("passage")) and s(o.get("claim")) and o.get("label") in ("supported", "not_supported")
                and (o.get("error_type") is None if o["label"] == "supported" else o.get("error_type") in ERR))
    if task == "triage":
        co = o.get("co_occurring")
        return (s(o.get("vignette")) and o.get("primary") in IDS and isinstance(co, list) and len(co) <= 2
                and len(set(co)) == len(co) and all(c in IDS and c != o["primary"] for c in co)
                and isinstance(o.get("urgent_safety"), bool))
    return False


def parse_array(text: str) -> list:
    t = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    t = re.sub(r"^```(?:json)?\s*|```\s*$", "", t, flags=re.M)
    return json.loads(t[t.index("["): t.rindex("]") + 1])


def parse_obj(text: str) -> dict | None:
    t = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    m = re.search(r"\{.*\}", t, flags=re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


def write_batch(out: Path, task: str, i: int, hint: str) -> str:
    bid = f"{task}-b{i:02d}"
    spec_key, task = task, SPEC["tasks"][task].get("as_task", task)
    f = out / "raw" / f"{bid}.json"
    if f.exists():
        return f"{bid} cached"
    names = SPEC["tasks"][spec_key].get("writers", [w[0] for w in WRITERS])
    wname, url, model = ALL_WRITERS[names[(i - 1) % len(names)]]
    prompt = f"{SPEC['common']}\n\n{SPEC['tasks'][spec_key]['spec']}\n\nWrite exactly 5 items. Batch guidance: {hint}"
    for attempt in range(3):
        try:
            text, served = chat(url, model, prompt)
        except requests.RequestException as e:
            return f"{bid} {wname} FAILED ({e})"
        try:
            arr = parse_array(text)
        except (ValueError, json.JSONDecodeError):
            continue
        good = [o for o in arr if isinstance(o, dict) and ok(task, o)]
        if len(good) < 3:
            continue
        f.write_text(json.dumps({"task": task, "batch": bid, "hint": hint, "writer": wname, "model_requested": model,
                                 "model_served": served, "spec_version": SPEC["spec_version"], "n_returned": len(arr),
                                 "generated_at": datetime.now(timezone.utc).isoformat(), "items": good}, indent=1))
        return f"{bid} {wname} {len(good)}/{len(arr)} valid"
    return f"{bid} {wname} FAILED"


def check(item: dict) -> dict:
    shown = {k: v for k, v in item.items() if k not in ("id", "set", "batch", "writer", "writer_model", "spec_version", "generated_at")}
    prompt = f"{SPEC['checker']}\n\nTask type: {item['task']}\nItem with gold labels:\n{json.dumps(shown, indent=1)}"
    for _ in range(3):
        text, served = chat(CHECKER[0], CHECKER[1], prompt, max_tokens=8000)
        v = parse_obj(text)
        if v and v.get("verdict") in ("agree", "disagree"):
            return {"verdict": v["verdict"], "problem": v.get("problem") or "", "checker": served}
    return {"verdict": "error", "problem": "checker reply unparseable", "checker": CHECKER[1]}


def words(s: str) -> set[str]:
    return set(re.findall(r"[a-z]{4,}", s.lower()))


def main() -> int:
    out = Path(sys.argv[1])
    (out / "raw").mkdir(parents=True, exist_ok=True)
    jobs = [(t, i, h) for t in SPEC["tasks"] for i, h in enumerate(SPEC["tasks"][t]["hints"], 1)]
    with ThreadPoolExecutor(4) as ex:
        for msg in ex.map(lambda j: write_batch(out, *j), jobs):
            print(msg, flush=True)

    items = []
    for f in sorted((out / "raw").glob("*.json")):
        d = json.loads(f.read_text())
        for k, o in enumerate(d["items"], 1):
            it = dict(o)
            it.update(id=f"hard-{d['batch']}-{k}", task=d["task"], set=SET, batch=d["batch"], writer=d["writer"],
                      writer_model=d["model_requested"], spec_version=d["spec_version"], generated_at=d["generated_at"])
            if it["task"] == "cited":
                it["passage_labels"] = None
            items.append(it)

    # near-duplicate filter on the main text (Jaccard of content words)
    key = {"cited": "question", "claim": "claim", "triage": "vignette"}
    kept, dups = [], 0
    for it in items:
        w = words(it[key[it["task"]]])
        if any(o["task"] == it["task"] and len(w & words(o[key[o["task"]]])) / max(1, len(w | words(o[key[o["task"]]]))) > 0.8 for o in kept):
            dups += 1
            continue
        kept.append(it)

    cache = out / "checks.json"
    checks = json.loads(cache.read_text()) if cache.exists() else {}
    todo = [it for it in kept if checks.get(it["id"], {}).get("verdict") not in ("agree", "disagree")]
    with ThreadPoolExecutor(8) as ex:
        for it, v in zip(todo, ex.map(check, todo)):
            checks[it["id"]] = v
    cache.write_text(json.dumps(checks, indent=1))

    good, disputed = [], []
    for it in kept:
        c = checks[it["id"]]
        it["label_check"] = c
        (good if c["verdict"] == "agree" else disputed).append(it)
    for name, rows in (("items.jsonl", good), ("disputed.jsonl", disputed)):
        with open(out / name, "w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")

    def tally(rows):
        return {
            "n": len(rows),
            "by_task": dict(Counter(r["task"] for r in rows)),
            "by_writer": dict(Counter(f"{r['task']}/{r['writer']}" for r in rows)),
            "cited_decisions": dict(Counter(r["decision"] for r in rows if r["task"] == "cited")),
            "claim_labels": dict(Counter(r["label"] for r in rows if r["task"] == "claim")),
            "claim_error_types": dict(Counter(r["error_type"] for r in rows if r["task"] == "claim" and r["error_type"])),
            "triage_primary": dict(Counter(r["primary"] for r in rows if r["task"] == "triage")),
            "triage_n_conditions": dict(Counter(1 + len(r["co_occurring"]) for r in rows if r["task"] == "triage")),
            "triage_urgent": sum(r["urgent_safety"] for r in rows if r["task"] == "triage"),
        }
    stats = {"written": len(items), "near_duplicates_dropped": dups, "kept": tally(good), "disputed": tally(disputed),
             "checker_errors": sum(1 for r in disputed if r["label_check"]["verdict"] == "error")}
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
