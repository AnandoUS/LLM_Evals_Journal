"""
Why It's Called "Chat Completions", What "Stateless" Means, `.model_dump()` & Token Billing:

You will learn the origin of jargons like: "chat completion", "state" vs. "stateless", "sampling
temperature", "Pydantic model" (`.model_dump()`), "tokens" (`completion_tokens` vs.
`reasoning_tokens`), and "dual-source usage telemetry".

Problem: Setting `temperature=0` crashes many modern thinking models with HTTP 400 errors, calling
`.get()` or `json.dumps()` directly on an OpenAI SDK response crashes because it is not a `dict`,
and `completion_tokens` quietly bills invisible thinking tokens together with visible answer words.

Fix: Send self-contained `messages` lists to `chat.completions.create` without `temperature`, unpack
the SDK object into a plain `dict` via `.model_dump()`, and track both visible words and billed tokens.
"""

from __future__ import annotations  # Enables modern `dict | None` type-hint syntax on Python 3.9+

import json
from dataclasses import dataclass


# ==============================================================================
# LOCAL PRACTICE SIMULATOR (Mimics what a remote AI server sends back so this
# script runs offline for $0. In real code, `client.chat.completions.create(...)`
# sends the request over the internet and returns a real `ChatCompletion` object.)
# ==============================================================================
# `@dataclass` auto-writes `__init__(self, response_dict)` so this wrapper stays succinct:
@dataclass
class SimulatedChatCompletion:
    """Mimics OpenAI's custom reply object—notice it is NOT a plain Python `dict`!"""

    response_dict: dict

    def model_dump(self) -> dict:
        return self.response_dict


def simulated_server_chat_completions(
    model: str, messages: list[dict], temperature: float | None = None
) -> SimulatedChatCompletion:
    # Real reasoning models (like OpenAI o-series or *-high) reject custom `temperature` settings!
    if temperature is not None and "high" in model:
        raise ValueError(f"HTTP 400 from {model}: Unsupported parameter 'temperature' for reasoning models.")

    # Notice the server has ZERO memory of earlier calls—it only sees `messages` from THIS call!
    combined_user_text = " ".join(turn["content"] for turn in messages)
    if "sodium" in combined_user_text.lower():
        reply = "Store sodium metal under dry mineral oil or inert argon."
    else:
        reply = "Which chemical are you asking about? (I have no memory of earlier calls!)"

    return SimulatedChatCompletion(
        {
            "id": "chatcmpl-9f82a",
            "model": f"{model}-snapshot-2026-10",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": reply},
                }
            ],
            "usage": {
                "prompt_tokens": 18,
                "completion_tokens": 512,  # 500 hidden thinking tokens + 12 visible answer tokens!
                "completion_tokens_details": {"reasoning_tokens": 500},
            },
        }
    )


# ==============================================================================
# REAL EVALUATION LOGIC (Unpacking one chat completion reply)
# ==============================================================================
def call_and_unpack(model: str, prompt_text: str) -> dict:
    # MOTIVATION: Because an AI server wipes its memory completely clean after every single reply—unlike the ChatGPT website, where your browser remembers the open tab and quietly re-sends the whole conversation history behind the scenes—the server only knows who said what if every request hands over a script of speaker-labeled turns.
    # Wrapping even a single benchmark question inside a one-turn transcript list (`messages=[{"role": "user", "content": prompt_text}]`) gives that amnesiac server a self-contained dialogue to continue from scratch. In API jargon, stored memory of past turns is called "state", so a server with total amnesia between calls is "stateless", and generating the next `"assistant"` turn in that script is a "chat completion".
    # CONTEXT ON INNER WORKINGS: Why those exact two words, "chat" + "completions"? Early GPT-3 endpoints (2020) only did raw document autocomplete (`completions`: send `"Water boils at"`, get `" 100 °C"`), so when models were later trained on multi-speaker scripts (`"user"` vs. `"assistant"`), OpenAI named the dialogue endpoint `chat.completions`—and for benchmarking, statelessness is a gift because Question #1 can never leak into or bias Question #2!
    # USAGE DOWN THE LINE: Every evaluation job in the sweep sends a fresh one-item `messages` list so all 4,000 benchmark calls are completely isolated from one another.
    messages = [{"role": "user", "content": prompt_text}]

    # MOTIVATION: Because older LLM tutorials tell you to pass `temperature=0` ("zero randomness") for repeatable tests, yet modern thinking models lock their own internal randomness and immediately crash with an `HTTP 400` error if you send a custom `temperature`, hardcoding `temperature=0` breaks multi-model sweeps!
    # Calling `chat.completions.create(model=..., messages=messages)` *without* a `temperature` argument lets every model run at its native supported setting without crashing. In LLM jargon, "sampling temperature" (borrowed from physics) is the randomness dial on word choice—where `0` always picks the single likeliest next word and higher values allow creative jumps.
    # CONTEXT ON INNER WORKINGS: Why do reasoning models reject `temperature=0`? While working through a hard chemistry problem on their hidden scratchpad, they rely on slight randomness to explore alternative paths and back out of dead ends instead of getting trapped in one rigid, greedy phrase loop!
    # USAGE DOWN THE LINE: Leaving `temperature` unset lets one identical call function evaluate standard models and deep thinking models side by side—while multi-trial sampling (Phase 2) measures the natural randomness that remains.
    resp = simulated_server_chat_completions(
        model=model,
        messages=messages,
    )
    # (In real code with an OpenAI client, the line above is: `resp = client.chat.completions.create(...)`)

    # MOTIVATION: Because the OpenAI toolbox wraps the server's reply inside its own custom Python class object rather than a normal `{...}` dictionary, calling `.get(...)` directly on `resp` crashes with `AttributeError` and `json.dumps(resp)` refuses to save it!
    # Calling `raw = resp.model_dump()` unpacks that custom wrapper into ordinary Python dictionaries and lists (`dict` and `list`) that standard Python tools understand. In Python library jargon, OpenAI's wrapper object is a "Pydantic model", and `.model_dump()` converts it into a "plain dictionary representation".
    # CONTEXT ON INNER WORKINGS: Across a multi-vendor gateway, some models attach extra custom JSON keys that other models omit; reading dot attributes (`resp.choices[0].message.custom_field`) crashes when a key is absent, whereas `resp.model_dump()` preserves every standard and vendor-extra key inside a plain `dict` where `.get()` safely returns `None`!
    # USAGE DOWN THE LINE: Our retry wrapper calls `resp.model_dump()` immediately on receipt so every parser and JSONL writer works with simple Python dicts.
    raw = resp.model_dump()
    choice0 = raw["choices"][0]
    msg_dict = choice0["message"]

    # We write `or ""` because if a server sends `{"content": None}`, `.get("content", "")` still returns `None`!
    final_answer = (msg_dict.get("content") or "").strip()

    # MOTIVATION: Because AI models read and bill text in word-pieces ("tokens", roughly 3/4 of an English word) and bundle *invisible* scratchpad thinking inside `completion_tokens`, looking only at `completion_tokens` makes a 10-word answer look 500 words long—while counting only visible words hides how hard the model thought and what you paid!
    # Recording server token counts (`prompt_tokens`, `completion_tokens`, and `reasoning_tokens`) right beside plain Python `len(final_answer)` character and word counts captures both true API billing/effort and true visible reply length. In LLM evaluation jargon, pairing server token counters with local text lengths is "dual-source usage telemetry".
    # CONTEXT ON INNER WORKINGS: Notice `"completion_tokens"` uses that same historical word "completion" (everything generated to complete the turn): when `completion_tokens` is `512` on a 10-word answer, `500` tokens were spent inside hidden reasoning (`reasoning_tokens`) and only `12` were visible answer tokens (for 10 words)—and you are billed for all `512`!
    # USAGE DOWN THE LINE: Live progress logs and cost plots inspect `answer_words` for visible verbosity and `reasoning_tokens_api` / `completion_tokens` for thinking effort and dollar cost.
    usage = raw.get("usage") or {}  # `or {}` protects against local open servers returning `{"usage": None}`
    details = usage.get("completion_tokens_details") or {}

    # OpenAI nests `reasoning_tokens` inside `completion_tokens_details`; other gateways put it directly in `usage`:
    r_tok = details.get("reasoning_tokens", usage.get("reasoning_tokens"))

    return {
        "response_id": raw.get("id"),
        "resolved_model": raw.get("model"),
        "finish_reason": choice0.get("finish_reason"),
        "final_answer": final_answer,
        "answer_chars": len(final_answer),
        "answer_words": len(final_answer.split()),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "reasoning_tokens_api": r_tok,
    }


if __name__ == "__main__":
    print("=== 1. Proof That API Calls Are 'Stateless' (Zero Memory Between Calls) ===")
    call_1 = call_and_unpack("openai/gpt-6.2-astra-high", "How should sodium metal be stored?")
    call_2 = call_and_unpack("openai/gpt-6.2-astra-high", "What about potassium? Same way as that metal?")
    print(f"  Call 1 ('...sodium metal...')     -> \"{call_1['final_answer']}\"")
    print(f"  Call 2 ('...same as that metal?') -> \"{call_2['final_answer']}\"\n")

    print("=== 2. Why `.model_dump()` Is Needed Before Treating a Reply Like a Dict ===")
    raw_sdk_obj = simulated_server_chat_completions(
        model="openai/gpt-6.2-astra-high",
        messages=[{"role": "user", "content": "How should sodium metal be stored?"}],
    )
    try:
        raw_sdk_obj.get("choices")
    except AttributeError as err:
        print(f"  Calling `.get()` directly on SDK object crashed -> AttributeError: {err}")
    print(f"  After `.model_dump()`, is it a normal Python dict? -> {isinstance(raw_sdk_obj.model_dump(), dict)}\n")

    print("=== 3. Unpacked Dictionary & Hidden Thinking Token Billing ===")
    print(json.dumps(call_1, indent=2))
    print(
        f"\n[KEY TAKEAWAY] 'Stateless' means the server has total amnesia after every call (ideal for "
        f"independent test questions!), and 'completion_tokens' ({call_1['completion_tokens']}) bills for "
        f"hidden thinking ({call_1['reasoning_tokens_api']}) + visible answer ({call_1['answer_words']} words) combined!"
    )
