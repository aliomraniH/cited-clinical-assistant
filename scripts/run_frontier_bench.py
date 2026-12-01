"""Run the frontier comparison benchmark for the cloud-side contestants and grade every contestant.

Contestants run here (keys live in the cloud environment):
  openai   gpt-6.2-astra, OpenAI's newest frontier model, through api.openai.com
  ours     our configured component per task: cited -> Qwen/Qwen3.5-9B (the service's answer model),
           claim -> Qwen/Qwen3.8-27B (the grounded verifier), triage -> the overlap + triage pipeline
           (Qwen3.5-9B phrase extractor, SapBERT matching, triage.py, negation-aware risk check in risk.py)
           with the LLM triage step (llm_triage.py, Qwen3.8-27B names primary / co_occurring)
  fable_api Claude Fable 5.2 through the Anthropic API (CCA_ANTHROPIC_KEY), the no-click route
  ours_nothink cited items only: the answerer with thinking off + retry on empty content
  qwen27b  reference row: Qwen/Qwen3.8-27B with the plain prompt on every task

Claude Fable 5.2 runs inside the context-free benchmark artifact (sample capability); export its
responses to a JSONL file and pass --import name=path so they are graded with the same code.

  python scripts/run_frontier_bench.py --items /mnt/project-files/benchmark/public_pubmedqa_mh/items.jsonl \
      /mnt/project-files/benchmark/synthetic_fable52/items.jsonl --out /mnt/project-files/benchmark/runs/<id> \
      --contestants openai ours qwen27b --import fable=/path/fable_responses.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cca.bench import build_prompt, grade, parse_reply, summarize  # noqa: E402

OPENAI_MODEL = "gpt-6.2-astra"
FABLE_MODEL = "claude-fable-5-2"
HF = os.environ.get("CCA_BASE_URL", "https://router.huggingface.co/v1").rstrip("/")
_lock = threading.Lock()


def chat(url: str, model: str, prompt: str, openai: bool, reasoning_effort: str | None = None,
         retry_empty: bool = False) -> str:
    body = {"model": model, "messages": [{"role": "user", "content": prompt}]}
    if openai:
        body["max_completion_tokens"] = 16000
    else:
        body.update(temperature=0.0, max_tokens=6000)
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
    for attempt in range(4):
        try:
            r = requests.post(f"{url}/chat/completions", json=body, timeout=300,
                              headers={"Authorization": "Bearer proxy-injected"})
            if r.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"{r.status_code}")
            r.raise_for_status()
            text = r.json()["choices"][0]["message"].get("content") or ""
            if not text and retry_empty and attempt < 3:
                raise requests.HTTPError("empty content")
            return text
        except (requests.RequestException, KeyError) as e:
            if attempt == 3:
                raise
            time.sleep(5 * 2 ** attempt)
    return ""


_anthropic = None


def fable(prompt: str) -> str:
    """Claude Fable 5.2 through the API: one memoryless call, the prompt and nothing else.

    No server-side fallback on purpose: a fallback would answer with another model and blur the
    measurement. A refusal is recorded as the reply text "REFUSAL:<category>" and grades as wrong.
    """
    global _anthropic
    import anthropic
    with _lock:
        if _anthropic is None:
            _anthropic = anthropic.Anthropic(api_key=os.environ["CCA_ANTHROPIC_KEY"], max_retries=4)
    msg = _anthropic.messages.create(model=FABLE_MODEL, max_tokens=16000,
                                     messages=[{"role": "user", "content": prompt}])
    if msg.stop_reason == "refusal":
        cat = getattr(getattr(msg, "stop_details", None), "category", None)
        return f"REFUSAL:{cat}"
    return "".join(b.text for b in msg.content if b.type == "text")


_triager = None


def _cached(kind: str, fn):
    """Cache an LLM step's output by input text in $CCA_BENCH_CACHE/<kind>.json, so embedder variants
    can be compared on the same extracted phrases and the same LLM triage output."""
    d = os.environ.get("CCA_BENCH_CACHE")
    if not d:
        return fn
    path = Path(d) / f"{kind}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    store = json.loads(path.read_text()) if path.exists() else {}

    lock = threading.Lock()  # not _lock: the triage step runs while _lock is held

    def wrapped(text):
        with lock:
            if text in store:
                return store[text]
        out = fn(text)
        with lock:
            store[text] = out
            path.write_text(json.dumps(store))
        return out
    wrapped.backed_only = getattr(fn, "backed_only", False)
    return wrapped


def ours_triage(text: str) -> str:
    """Our pipeline's answer, written in the benchmark's reply format."""
    global _triager
    from cca.answer import ChatClient
    from cca.overlap import OverlapAgent, SapBERTEmbedder, llm_extract
    from cca.risk import at_risk
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from run_ed_eval import BASELINE
    with _lock:
        if _triager is None:
            client = ChatClient("Qwen/Qwen3.5-9B", base_url=HF, api_key="proxy-injected")
            from cca.llm_triage import MODEL as TRIAGE_MODEL, LLMTriage
            from cca.overlap import Params, STEmbedder
            # CCA_EMBEDDER: "sapbert" (default) or a sentence-transformers name/path, e.g. the weak-point
            # fine-tune a_sym; CCA_MATCH_CUTOFF overrides the phrase-to-symptom cutoff tuned for SapBERT.
            name = os.environ.get("CCA_EMBEDDER", "sapbert")
            emb = SapBERTEmbedder() if name == "sapbert" else STEmbedder(name)
            params = BASELINE
            if os.environ.get("CCA_MATCH_CUTOFF"):
                params = Params(**{**vars(BASELINE), "cutoff": float(os.environ["CCA_MATCH_CUTOFF"])})
            judge = None if os.environ.get("CCA_TRIAGE_LLM") == "off" else _cached("llm_triage", LLMTriage(ChatClient(TRIAGE_MODEL, base_url=HF, api_key="proxy-injected"),
                            ["gad", "depression", "ptsd", "ocd", "adhd", "substance_use", "eating_disorder"]))
            _triager = OverlapAgent(emb, params=params, extractor=_cached("phrases", lambda t: llm_extract(t, client)),
                                    triage_llm=judge)
    phrases = _triager.extractor(text)
    with _lock:  # the embedder is not thread safe
        agent = _triager
        saved = agent.extractor
        agent.extractor = lambda _t: phrases
        try:
            r = agent.analyze(text)
        finally:
            agent.extractor = saved
    if r.crisis:  # our pipeline stops at risk language and routes to crisis resources, naming no condition
        return json.dumps({"primary": None, "co_occurring": [], "urgent_safety": True, "reason": "crisis routing"})
    t = r.triage
    urgent = bool(t["red_flags"]) or at_risk(text)  # a denied mention ("denies self-harm") is not urgent
    return json.dumps({"primary": t["primary"], "co_occurring": t["co_occurring"], "urgent_safety": urgent,
                       "reason": t["message"], "check_also": t["check_also"], "red_flags": [f["id"] for f in t["red_flags"]]})


def respond(contestant: str, item: dict) -> tuple[str, str]:
    """Returns (model id actually used, raw reply text)."""
    p = build_prompt(item)
    if contestant == "openai":
        return OPENAI_MODEL, chat("https://api.openai.com/v1", OPENAI_MODEL, p, True)
    if contestant == "fable_api":
        return FABLE_MODEL, fable(p)
    if contestant == "qwen27b":
        return "Qwen/Qwen3.8-27B", chat(HF, "Qwen/Qwen3.8-27B", p, False)
    if contestant == "ours":
        if item["task"] == "cited":
            return "Qwen/Qwen3.5-9B", chat(HF, "Qwen/Qwen3.5-9B", p, False)
        if item["task"] == "claim":
            return "Qwen/Qwen3.8-27B", chat(HF, "Qwen/Qwen3.8-27B", p, False)
        return "cca-triage(Qwen3.5-9B+SapBERT+Qwen3.8-27B)", ours_triage(item["vignette"])
    if contestant == "ours_nothink" and item["task"] == "cited":
        # diagnostic: the cited answerer with thinking off and a retry on empty content, as the service now calls it
        return "Qwen/Qwen3.5-9B(reasoning_effort=none)", chat(HF, "Qwen/Qwen3.5-9B", p, False, "none", True)
    raise ValueError(contestant)


def load(paths: list[Path]) -> list[dict]:
    return [json.loads(l) for p in paths for l in p.read_text().splitlines() if l.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--contestants", nargs="*", default=["openai", "ours", "qwen27b"])
    ap.add_argument("--import", dest="imports", nargs="*", default=[], help="name=responses.jsonl ({id, model, text})")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    items = load(args.items)
    if args.limit:
        items = items[: args.limit]
    args.out.mkdir(parents=True, exist_ok=True)

    for c in args.contestants:
        path = args.out / f"responses_{c}.jsonl"
        done = {json.loads(l)["id"] for l in path.read_text().splitlines()} if path.exists() else set()
        todo = [it for it in items if it["id"] not in done]
        print(f"{c}: {len(todo)} to run", flush=True)

        def one(it, c=c, path=path):
            t0 = time.monotonic()
            try:
                model, text = respond(c, it)
                err = None
            except Exception as e:  # a failure is a result too
                model, text, err = None, "", f"{type(e).__name__}: {e}"[:300]
            row = {"id": it["id"], "contestant": c, "model": model, "text": text, "error": err,
                   "latency_s": round(time.monotonic() - t0, 2)}
            with _lock, open(path, "a") as fh:
                fh.write(json.dumps(row) + "\n")

        workers = 2 if c == "ours" else args.workers
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(one, todo))

    names = list(args.contestants) + [s.split("=", 1)[0] for s in args.imports]
    files = {c: args.out / f"responses_{c}.jsonl" for c in args.contestants}
    files.update({s.split("=", 1)[0]: Path(s.split("=", 1)[1]) for s in args.imports})
    by_id = {it["id"]: it for it in items}
    report, graded = {}, []
    for c in names:
        rows = {}
        for l in files[c].read_text().splitlines():
            r = json.loads(l)
            rows[r["id"]] = r  # last write wins
        pairs = []
        for iid, it in by_id.items():
            r = rows.get(iid)
            g = grade(it, parse_reply(r["text"]) if r else None)
            g["missing"] = r is None
            pairs.append((it, g))
            graded.append({"contestant": c, "id": iid, "set": it.get("set") or it.get("source"), **g})
        report[c] = {"models": sorted({r["model"] for r in rows.values() if r.get("model")}),
                     "missing": sum(g["missing"] for _, g in pairs),
                     "errors": sum(1 for r in rows.values() if r.get("error")),
                     "all": summarize(pairs)}
        for s in sorted({it.get("set") for it in items if it.get("set")}):
            report[c][s] = summarize([(it, g) for it, g in pairs if it.get("set") == s])
    (args.out / "summary.json").write_text(json.dumps(report, indent=2))
    with open(args.out / "grades.jsonl", "w") as fh:
        for g in graded:
            fh.write(json.dumps(g) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
