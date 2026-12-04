"""Number-game 'participants' via the Claude API, with run hygiene.

One API call = one simulated participant who sees the examples and gives yes/no decisions.
  fmt  "list"   : all 100 numbers shown in a fresh random order; reply = array of the numbers judged IN.
       "form30" : 30 random probes per call, one forced boolean per probe (mirrors the human design,
                  where each participant rated ~30 targets per example set).
  mode "direct" : thinking disabled, effort low  -> fast judgment, no deliberation.
       "think"  : adaptive thinking, effort medium -> deliberate (reasoning is internal, not returned).

Hygiene: every call is appended to a JSONL file as soon as it returns (never rewritten). A call id is
"<set>|<fmt>|<mode>|<rep>"; rerunning the same job skips ids already present, so runs are resumable and
cannot overwrite earlier draws. Errors and refusals are logged as records too, never silently dropped.
Model ID is pinned and the model actually served is recorded on each record.
"""
from __future__ import annotations

import hashlib
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import anthropic

MODEL = "claude-haiku-5-5"

INTRO = ("You are taking part in a psychology experiment on how people learn concepts.\n\n"
         "A computer program has a hidden set of numbers between 1 and 100, defined by some concept or rule. "
         "It picked these random examples from the set: {examples}\n\n")
ASK_LIST = ("For each number below, decide whether it is also in the hidden set. "
            "List the numbers you think ARE in the set.\nNumbers: {numbers}")
ASK_FORM = "For every number in the form, answer true if you think it is also in the hidden set, false if not."

PROMPT_HASH = hashlib.sha256((INTRO + ASK_LIST + ASK_FORM).encode()).hexdigest()[:12]

# Sampling-instruction manipulation (e10). "base" is the original wording above (unchanged).
INTROS = {
    "base": INTRO,
    "teacher": ("You are taking part in a psychology experiment on how people learn concepts.\n\n"
                "A teacher has a hidden set of numbers between 1 and 100, defined by some concept or rule. "
                "The teacher chose these examples from the set to help you figure out the concept: {examples}\n\n"),
    "random": ("You are taking part in a psychology experiment on how people learn concepts.\n\n"
               "A computer program has a hidden set of numbers between 1 and 100, defined by some concept or rule. "
               "It drew these examples from the set with a random number generator, so every number in the set was "
               "equally likely to be drawn; the examples were not chosen to be typical or helpful: {examples}\n\n"),
}
COND_HASH = {c: hashlib.sha256((t + ASK_LIST).encode()).hexdigest()[:12] for c, t in INTROS.items()}


def _rng(call_id: str) -> random.Random:
    # deterministic per call id, so a rerun of a failed id sees the same probe order
    return random.Random(int(hashlib.sha256(call_id.encode()).hexdigest()[:12], 16))


def build(examples: list[int], fmt: str, call_id: str, cond: str = "base"):
    rng = _rng(call_id)
    intro = INTROS[cond]
    ex = ", ".join(map(str, examples))
    if fmt == "list":
        probes = list(range(1, 101)); rng.shuffle(probes)
        prompt = intro.format(examples=ex) + ASK_LIST.format(numbers=", ".join(map(str, probes)))
        schema = {"type": "object", "properties": {"yes": {"type": "array", "items": {"type": "integer"}}},
                  "required": ["yes"], "additionalProperties": False}
    elif fmt == "form30":
        probes = rng.sample(range(1, 101), 30)
        prompt = INTRO.format(examples=ex) + ASK_FORM
        schema = {"type": "object", "properties": {f"n{p}": {"type": "boolean"} for p in probes},
                  "required": [f"n{p}" for p in probes], "additionalProperties": False}
    else:
        raise ValueError(fmt)
    return probes, prompt, {"type": "json_schema", "schema": schema}


def mode_kwargs(mode: str, fmt_schema: dict) -> dict:
    if mode == "direct":
        return {"thinking": {"type": "disabled"}, "output_config": {"effort": "low", "format": fmt_schema}}
    if mode == "think":
        return {"output_config": {"effort": "medium", "format": fmt_schema}}
    raise ValueError(mode)


def participant(client, examples, fmt, mode, call_id, cond="base") -> dict:
    probes, prompt, schema = build(examples, fmt, call_id, cond)
    rec = {"id": call_id, "examples": examples, "fmt": fmt, "mode": mode, "probes": probes,
           "model_requested": MODEL, "prompt_hash": PROMPT_HASH if cond == "base" else COND_HASH[cond],
           "ts": time.time()}
    if cond != "base":
        rec["cond"] = cond
    try:
        r = client.messages.create(model=MODEL, max_tokens=16000,
                                   messages=[{"role": "user", "content": prompt}], **mode_kwargs(mode, schema))
        rec.update(model=r.model, stop_reason=r.stop_reason, request_id=r._request_id,
                   in_tok=r.usage.input_tokens, out_tok=r.usage.output_tokens)
        if r.stop_reason != "end_turn":
            rec["error"] = f"stop_reason={r.stop_reason}"
            return rec
        d = json.loads(next(b.text for b in r.content if b.type == "text"))
        if fmt == "list":
            raw = d["yes"]
            rec["dup"] = len(raw) - len(set(raw))
            rec["out_of_range"] = sum(1 for v in raw if not 1 <= v <= 100)
            yes = sorted({v for v in raw if 1 <= v <= 100})
        else:
            yes = sorted(int(k[1:]) for k, v in d.items() if v)
        rec["yes"] = yes
    except Exception as e:  # logged, never dropped
        rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    return rec


def run_jobs(jobs: list[tuple[str, list[int], str, str]], out: Path, workers: int = 8) -> None:
    """jobs: (call_id, examples, fmt, mode). Appends to `out`; skips ids already logged without error."""
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            if "error" not in r:
                done.add(r["id"])
    todo = [j for j in jobs if j[0] not in done]
    print(f"{len(jobs)} jobs, {len(done)} already done, {len(todo)} to run -> {out}", flush=True)
    client = anthropic.Anthropic(max_retries=8)
    lock = threading.Lock()
    n_err = 0
    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex, open(out, "a") as f:
        futs = [ex.submit(participant, client, j[1], j[2], j[3], j[0], *j[4:]) for j in todo]
        for i, fu in enumerate(as_completed(futs), 1):
            rec = fu.result()
            n_err += "error" in rec
            with lock:
                f.write(json.dumps(rec) + "\n"); f.flush()
            if i % 100 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}  errors={n_err}  {time.time()-t0:.0f}s", flush=True)
