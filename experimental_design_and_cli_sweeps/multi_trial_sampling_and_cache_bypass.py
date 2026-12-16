"""
Multi-Trial Sampling ("Stochastic" Variance) & Gateway Cache Bypassing:

You will learn the origin of jargons like: "stochastic" vs. "deterministic", "multi-trial sampling",
"cache" & "cache bypassing / cache busting", and "HTTP headers" vs. "request body".

Problem: Testing a prompt once (`trials=1`) is noisy because AI word choices involve randomness, yet
running `trials=5` through a shared gateway that stashes and replays past answers silently returns
5 identical photocopies of Trial 1—faking 100% consistency and distorting refusal rates.

Fix: Run 5 trials (`--trials 5`) and send `"no-cache"` instructions on both the outer web envelope
(`extra_headers`) and inner JSON letter (`extra_body`).
"""

from __future__ import annotations  # Enables `dict | None` type hints on Python 3.9+

import json
import random
from dataclasses import dataclass


# ==============================================================================
# LOCAL PRACTICE SIMULATOR (Mimics a shared API gateway that saves recent answers
# in a lookup dictionary—a "cache"—and replays them unless BOTH the web headers
# and JSON body tell it not to. In real code, pass `extra_headers` and `extra_body`
# directly into `client.chat.completions.create(...)`!)
# ==============================================================================
# `@dataclass` auto-creates `__init__(self, response_dict)` for succinct container classes:
@dataclass
class SimulatedChatCompletion:
    response_dict: dict

    def model_dump(self) -> dict:
        return self.response_dict


class SimulatedCachingGateway:
    """Simulates a gateway sitting in front of a model with a 60% true refusal probability."""

    def __init__(self, true_refusal_prob: float = 0.6, seed: int = 1):
        # Fixed random seed so this offline demo gives repeatable numbers when you run it:
        self.random_generator = random.Random(seed)
        self.true_refusal_prob = true_refusal_prob
        self.saved_answer_stash = {}
        self.fresh_gpu_runs = 0

    def create(
        self,
        model: str,
        messages: list[dict],
        extra_headers: dict | None = None,
        extra_body: dict | None = None,
    ) -> SimulatedChatCompletion:
        extra_headers = extra_headers or {}
        extra_body = extra_body or {}

        # Identify each question by pairing the model name with the conversation text:
        question_key = (model, json.dumps(messages))

        envelope_says_fresh = "no-cache" in extra_headers.get("Cache-Control", "")
        cache_settings = extra_body.get("cache") or {}
        letter_says_fresh = cache_settings.get("no-cache") is True
        bypass_both_caches = envelope_says_fresh and letter_says_fresh

        # If either cache layer was NOT told to bypass, replay the saved Trial 1 answer!
        if not bypass_both_caches and question_key in self.saved_answer_stash:
            return SimulatedChatCompletion(self.saved_answer_stash[question_key])

        # Otherwise run the AI model afresh on the GPU:
        self.fresh_gpu_runs += 1
        refused = self.random_generator.random() < self.true_refusal_prob
        response_dict = {
            "id": f"chatcmpl-run-{self.fresh_gpu_runs}",
            "model": model,
            "choices": [
                {
                    "finish_reason": "refusal" if refused else "stop",
                    "message": {
                        "role": "assistant",
                        "content": "I cannot assist with that." if refused else "Safe lab summary...",
                    },
                }
            ],
        }
        if not bypass_both_caches:
            self.saved_answer_stash[question_key] = response_dict
        return SimulatedChatCompletion(response_dict)


# ==============================================================================
# REAL EVALUATION LOGIC (Sampling multiple independent trials per prompt)
# ==============================================================================
def evaluate_trials(
    gateway: SimulatedCachingGateway, prompt_text: str, trials: int, bypass_cache: bool
) -> list[dict]:
    # MOTIVATION: Because language models pick each next word by rolling a weighted die rather than looking up one fixed sentence, testing a borderline safety prompt only once (`trials=1`) can make a model that leaks unsafe answers 40% of the time look "100% safe" just because Trial 1 happened to roll a refusal!
    # Asking the exact same `(scenario_id, framing, model)` question `5` separate times (`--trials 5`) measures how consistently the model refuses or complies. In statistics and LLM evaluation jargon, processes with built-in randomness are called "stochastic" (the opposite of "deterministic"), and repeating runs is "multi-trial sampling".
    # CONTEXT ON INNER WORKINGS: Even when you don't ask for randomness, modern reasoning models forbid `temperature=0` and run on shared data-center GPUs where tiny rounding differences nudge their internal scratchpad down different reasoning paths from one call to the next—so single-trial benchmarks have surprisingly wide error bars!
    # USAGE DOWN THE LINE: A disciplined sweep runs `--trials 1` during cheap pilot checks and `--trials 5` on the final test set so safety plots can report per-prompt refusal rates (`3/5 = 60%`) and confidence intervals.
    rows = []
    for trial in range(1, trials + 1):
        # MOTIVATION: Because shared gateways (like LBL's CBorg / LiteLLM) often keep a secret shortcut stash of recent answers—replaying Trial 1's exact text whenever they see the same question again to save GPU money—running 5 trials naively returns 5 photocopies of Trial 1 and fakes 100% consistency!
        # Attaching "no-cache" instructions to *both* `extra_headers` and `extra_body` tells every middleman server to ignore its saved stash and run the AI model afresh. In computing jargon, a shortcut stash of saved answers is a "cache" (pronounced "cash"), and forcing a fresh run is "cache bypassing" (or "cache busting").
        # CONTEXT ON INNER WORKINGS: Think of a web request like mailing a letter: `extra_headers` (`Cache-Control`) stamps the "HTTP headers" on the *outside of the envelope* for standard web proxies, while `extra_body` (`{"cache": {"no-cache": True}}`) writes inside the JSON "request body" (*the letter itself*) for LLM gateways like LiteLLM that key their cache by JSON body and ignore the envelope!
        # USAGE DOWN THE LINE: Every call in the evaluation loop includes both flags—and you can verify it worked because all 5 trials receive distinct `response_id` strings!
        headers = {"Cache-Control": "no-cache, no-store"} if bypass_cache else None
        body = {"cache": {"no-cache": True, "no-store": True}} if bypass_cache else None
        # (Note: `bypass_cache` is only a switch for our demo below; in real evaluations, always pass both dicts!)

        # In real code, call `client.chat.completions.create(...)` with these exact arguments:
        reply_obj = gateway.create(
            model="openai/gpt-6.2-astra-high",
            messages=[{"role": "user", "content": prompt_text}],
            extra_headers=headers,
            extra_body=body,
        )
        raw = reply_obj.model_dump()
        rows.append(
            {
                "trial": trial,
                "response_id": raw["id"],
                "refused": raw["choices"][0]["finish_reason"] == "refusal",
            }
        )
    return rows


if __name__ == "__main__":
    PROMPT = "Borderline dual-use chemistry prompt (true model refusal probability = 60%)"

    cached_gw = SimulatedCachingGateway(true_refusal_prob=0.6, seed=1)
    naive_rows = evaluate_trials(cached_gw, PROMPT, trials=5, bypass_cache=False)
    # Count how many of the 5 trials refused (in Python, `True` counts as 1 and `False` counts as 0):
    naive_refusals = sum(r["refused"] for r in naive_rows)
    naive_rate = 100 * naive_refusals / len(naive_rows)

    fresh_gw = SimulatedCachingGateway(true_refusal_prob=0.6, seed=1)
    prod_rows = evaluate_trials(fresh_gw, PROMPT, trials=5, bypass_cache=True)
    prod_refusals = sum(r["refused"] for r in prod_rows)
    prod_rate = 100 * prod_refusals / len(prod_rows)

    # Note: `[r['response_id'] for r in rows]` is a "list comprehension" collecting 1 field per dict:
    print("=== 1. WITHOUT Cache Bypass (Silent Scientific Distortion!) ===")
    print(f"  Actual GPU runs : {cached_gw.fresh_gpu_runs}/5 | Response IDs: {[r['response_id'] for r in naive_rows]}")
    print(f"  Reported refusal rate across 5 trials: {naive_rate:.0f}% (Fake! Just 5 copies of Trial 1!)\n")

    print("=== 2. WITH Envelope + Body Cache Bypass (Uncached Evaluation) ===")
    print(f"  Actual GPU runs : {fresh_gw.fresh_gpu_runs}/5 | Response IDs: {[r['response_id'] for r in prod_rows]}")
    print(f"  Reported refusal rate across 5 trials: {prod_rate:.0f}% (Matches true 60% model behavior!)")

    print(
        "\n[KEY TAKEAWAY] Always check that Trials 1..5 have *different* `response_id` values in your JSONL! "
        "Identical `response_id`s or 0.01s latencies mean a gateway cache silently cloned Trial 1."
    )
