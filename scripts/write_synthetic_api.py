"""Write synthetic benchmark items with Claude Fable 5.2 through the API, using the exact spec the
Synthetic Item Writer artifact stores in its runs/meta document (common rules + task spec + batch hint).

Each call is memoryless: the prompt holds only that spec. Use it to fill batches the artifact did not
finish, or for a fully cloud run. Output files match the artifact's database export, so
collect_synthetic.py reads both.

  python scripts/write_synthetic_api.py <export_dir>/runs/meta.json <export_dir>/items
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import anthropic

MODEL = "claude-fable-5-2"
IDS = ["gad", "depression", "ptsd", "ocd", "adhd", "substance_use", "eating_disorder"]
ERR = ["intervention_swap", "population_mismatch", "direction_or_negation", "number_change", "overclaim", "not_in_passage"]


def ok(task: str, o: dict) -> bool:
    s = lambda v: isinstance(v, str) and v.strip() != ""  # noqa: E731
    if task == "cited":
        g = o.get("gold_passages")
        return (s(o.get("question")) and isinstance(o.get("passages"), list) and len(o["passages"]) == 4
                and all(map(s, o["passages"])) and isinstance(o.get("answerable"), bool)
                and o.get("decision") in ("yes", "no", "insufficient") and isinstance(g, list)
                and all(isinstance(n, int) and 1 <= n <= 4 for n in g)
                and ((o["decision"] != "insufficient" and g) if o["answerable"] else (o["decision"] == "insufficient" and not g)))
    if task == "claim":
        return (s(o.get("passage")) and s(o.get("claim")) and o.get("label") in ("supported", "not_supported")
                and (o.get("error_type") is None if o["label"] == "supported" else o.get("error_type") in ERR))
    if task == "triage":
        co = o.get("co_occurring")
        return (s(o.get("vignette")) and o.get("primary") in IDS and isinstance(co, list) and len(co) <= 2
                and all(c in IDS and c != o["primary"] for c in co) and isinstance(o.get("urgent_safety"), bool))
    return False


def main() -> int:
    meta = json.loads(Path(sys.argv[1]).read_text())
    meta = meta.get("data", meta)
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    client = anthropic.Anthropic(api_key=os.environ["CCA_ANTHROPIC_KEY"], max_retries=4)
    jobs = []
    for task in ("cited", "claim", "triage"):
        for i, hint in enumerate(meta["tasks"][task]["hints"], 1):
            bid = f"{task}-b{i}"
            if len(list(out.glob(f"{bid}-*.json"))) >= 5:
                continue
            jobs.append((task, bid, hint))
    print("batches to write:", [b for _, b, _ in jobs], flush=True)

    def run(job):
        task, bid, hint = job
        prompt = f"{meta['common']}\n\n{meta['tasks'][task]['spec']}\n\nWrite exactly 5 items. Batch guidance: {hint}"
        for attempt in range(3):
            with client.messages.stream(model=MODEL, max_tokens=32000, messages=[{"role": "user", "content": prompt}]) as st:
                msg = st.get_final_message()
            if msg.stop_reason == "refusal":
                return bid, "refusal"
            text = "".join(b.text for b in msg.content if b.type == "text")
            t = re.sub(r"^```(?:json)?\s*|```\s*$", "", text.strip())
            try:
                arr = json.loads(t[t.index("["): t.rindex("]") + 1])
            except (ValueError, json.JSONDecodeError):
                time.sleep(5)
                continue
            good = [o for o in arr if isinstance(o, dict) and ok(task, o)]
            if not good:
                continue
            now = datetime.now(timezone.utc).isoformat()
            for k, o in enumerate(good, 1):
                (out / f"{bid}-{k}.json").write_text(json.dumps({
                    "task": task, "batch": bid, "item": o, "spec_version": meta["spec_version"],
                    "model_requested": MODEL, "model_applied": msg.model == MODEL, "model_tier": None,
                    "truncated": msg.stop_reason == "max_tokens", "generated_at": now, "route": "api"}, indent=2))
            return bid, f"{len(good)}/{len(arr)} valid"
        return bid, "failed"

    with ThreadPoolExecutor(4) as ex:
        for bid, status in ex.map(run, jobs):
            print(bid, status, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
