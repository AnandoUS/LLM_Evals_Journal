"""
The OpenAI SDK Toolbox, Client-Server Basics, Environment Secrets & Gateway Timeouts:

You will learn the origin of jargons like: "API" (Application Programming Interface), "SDK"
(Software Development Kit), "client" vs. "server", "API gateway" / "proxy", "environment variables",
and "HTTP read timeout".

Problem: Hardcoding API passwords inside `.py` files leaks billing credentials when sharing code,
calling five different AI companies normally requires five incompatible libraries, and standard
30-second web timeouts disconnect slow "thinking" models before they finish reasoning.

Fix: Read terminal secrets via `os.environ`, aim one `OpenAI(base_url=...)` client messenger (using
only its `chat.completions` slice) at a unified translation gateway, and set `timeout=300.0`s.
"""

# Seen at the top of modern Python files: lets Python 3.9+ evaluate optional input/output type
# labels (`x: str`, `-> dict`, `dict | None`) lazily—even when referencing classes defined later below!
from __future__ import annotations

import os
from dataclasses import dataclass

# A quick map of everything the `openai` Python library ("SDK" = Software Development Kit) can do,
# compared against the ONE tool an LLM text evaluation actually uses:
OPENAI_SDK_TOOLBOX = {
    "client.images": "Generate or edit pictures (DALL-E / image models) -> NOT used here",
    "client.audio": "Transcribe speech to text or read text aloud -> NOT used here",
    "client.embeddings": "Turn text into number lists for similarity search -> NOT used here",
    "client.files / fine_tuning": "Upload training datasets to customize model weights -> NOT used here",
    "client.responses": "Newer server-remembered agent & web-search API -> NOT used here",
    "client.chat.completions": "Send a chat message list in, get one model reply out -> USED FOR EVALUATION!",
}

# Model ID names accepted by our gateway ("lbl/..." = models running on local lab GPUs;
# the rest route to commercial cloud companies like OpenAI, Google, and Amazon):
COMMERCIAL_MODELS = [
    "openai/gpt-6.2-astra-high",
    "google/claude-fable-5-2-high",
    "amazon/claude-opus-5-5-high",
    "gemini-4-carbon-high",
]

LBL_OPEN_MODELS = [
    "lbl/gpt-oss-120b-high",
    "lbl/gemma-4-thinking",
]


# ==============================================================================
# LOCAL PRACTICE SIMULATOR (Why is this here? So you can run this file offline
# for $0 without buying an API key! Software engineers often call a local fake
# server like this a "mock" or "stand-in"—like a flight simulator that lets us
# trigger slow timeouts safely. In real code, delete this simulator section and
# write one line at the top of your file: `from openai import OpenAI`)
# ==============================================================================
# `@dataclass` is a built-in Python shortcut used across modern AI libraries: it automatically
# writes `__init__(self, response_dict)` from the listed fields so container classes stay succinct!
@dataclass
class SimulatedChatCompletion:
    """Mimics the reply object returned by OpenAI's library."""

    response_dict: dict

    def model_dump(self) -> dict:
        # Unpacks the custom library object into an ordinary Python dictionary:
        return self.response_dict


class SimulatedCompletionsTool:
    """Handles the final `.create(...)` step of `client.chat.completions.create(...)`."""

    def __init__(self, client: SimulatedOpenAI):
        self.client = client

    def create(self, model: str, messages: list[dict]) -> SimulatedChatCompletion:
        # Deep "high" / "thinking" models pretend to think for 95 seconds; fast models take 2 seconds:
        simulated_think_seconds = 95.0 if ("high" in model or "thinking" in model) else 2.0
        if simulated_think_seconds > self.client.timeout:
            raise TimeoutError(
                f"{model} needed {simulated_think_seconds}s to finish thinking, "
                f"which exceeded timeout={self.client.timeout}s!"
            )

        return SimulatedChatCompletion(
            {
                "id": "chatcmpl-demo01",
                "model": f"{model}-20261101",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": f"Safe summary from {model}"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 24, "completion_tokens": 410},
            }
        )


class SimulatedChatMenu:
    """Connects `.chat` to `.completions` so `client.chat.completions.create(...)` works with dots."""

    def __init__(self, client: SimulatedOpenAI):
        self.completions = SimulatedCompletionsTool(client)


class SimulatedOpenAI:
    """Local simulator matching `OpenAI(base_url=..., api_key=..., timeout=..., max_retries=...)`."""

    def __init__(self, base_url: str, api_key: str, timeout: float = 60.0, max_retries: int = 2):
        self.base_url = base_url
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max_retries
        # OpenAI organizes its tools like nested folders separated by dots (`client.chat.completions`):
        self.chat = SimulatedChatMenu(self)


# ==============================================================================
# REAL EVALUATION LOGIC (In production, swap `SimulatedOpenAI` for `OpenAI`)
# ==============================================================================
def build_gateway_client(timeout_s: float = 300.0) -> SimulatedOpenAI:
    # MOTIVATION: Because typing your private billing password directly inside a `.py` file exposes your account if you email the script or upload it to GitHub, we store passwords in your terminal session instead of inside the code.
    # Looking up the optional web address with `os.environ.get(..., default)` and requiring the password with `os.environ["CBORG_API_KEY"]` reads variables you set in your terminal (`export CBORG_API_KEY="sk-..."`) and stops immediately if the password was forgotten. In programming jargon, settings stored in your terminal session are called "environment variables".
    # CONTEXT ON INNER WORKINGS: Notice why one line uses `.get(...)` while the next uses square brackets `[...]`: `.get()` politely returns a fallback value if missing, whereas `os.environ["CBORG_API_KEY"]` crashes on line 1 with `KeyError`—saving you from launching 4,000 questions with an empty password that all fail with permission errors!
    # USAGE DOWN THE LINE: The main runner checks `CBORG_API_KEY` at startup, and anyone outside LBL can point `CBORG_BASE_URL` at OpenRouter, Ollama (`http://localhost:11434/v1`), or a local vLLM server.
    base_url = os.environ.get("CBORG_BASE_URL", "https://api.cborg.lbl.gov/v1")
    api_key = os.environ["CBORG_API_KEY"]

    # MOTIVATION: Because whenever two computers talk over the internet, your laptop placing the order needs a reusable messenger object that remembers *where* the remote AI computer lives and *what* password badge to show—and we want that one messenger to reach OpenAI, Claude, Gemini, and local lab models alike!
    # Creating `client = OpenAI(base_url=..., api_key=...)` builds that messenger (using OpenAI's "SDK", or Software Development Kit—a pre-built Python toolbox for talking to an "API", a direct program-to-program menu) and aims it at a central translation server. In computing jargon, your script placing requests is the "client", the remote GPU machine answering is the "server", and the multi-vendor translator in the middle is an "API gateway" (or "proxy").
    # CONTEXT ON INNER WORKINGS: Although the `openai` toolbox includes tools for images, audio, embeddings, and fine-tuning, our evaluation workflow uses *only* `client.chat.completions.create(...)`; and because almost every AI company and open-source server (`vLLM`, `Ollama`, `LiteLLM`) copied OpenAI's message format as a shared standard, changing `base_url` lets OpenAI's Python toolbox talk to non-OpenAI models seamlessly!
    # USAGE DOWN THE LINE: The evaluation runner passes this single `client` object into every worker thread to evaluate all commercial and open-weight models through one identical function.
    client = SimulatedOpenAI(
        base_url=base_url,
        api_key=api_key,
        # MOTIVATION: Because "thinking" models quietly write pages of internal scratchpad reasoning before sending back a single word of answer, a normal 30-second web limit hangs up the phone while the AI is still halfway through solving a hard chemistry question!
        # Setting `timeout=300.0` tells our `client` messenger to wait patiently for up to 5 full minutes of silence from the server before giving up. In networking jargon, the maximum silence allowed while waiting for a server's reply is the "HTTP read timeout".
        # CONTEXT ON INNER WORKINGS: Unless you ask for live word-by-word typing (`stream=True`), the server waits until 100% of both the internal thinking steps and final answer are done before sending back one complete package—so a slow 120-billion-parameter model thinking for 95 seconds looks completely silent on the wire until second 95!
        # USAGE DOWN THE LINE: Every call in our evaluation sweep inherits this `300.0`-second patience window so deep reasoning models are not cut off mid-thought.
        timeout=timeout_s,
        max_retries=0,  # Turn off hidden SDK retries so our own retry loop controls them (Phase 5)
    )
    return client


if __name__ == "__main__":
    print("=== 1. What Can the `openai` SDK Toolbox Do vs. What Our Evaluation Uses ===")
    # Note: `:<27` inside an f-string pads text with spaces to 27 characters so table columns line up:
    for tool_name, purpose in OPENAI_SDK_TOOLBOX.items():
        print(f"  {tool_name:<27} : {purpose}")

    print("\n=== 2. Missing Terminal Secret (`os.environ['CBORG_API_KEY']` Fail-Fast) ===")
    # Temporarily remove CBORG_API_KEY (if set in your terminal) to watch the fail-fast check trigger:
    saved_terminal_key = os.environ.pop("CBORG_API_KEY", None)
    try:
        build_gateway_client()
    except KeyError as exc:
        print(f"  Stopped immediately at line 1 before making broken calls -> KeyError({exc})")

    # Put a harmless dummy key into memory ONLY so our offline simulator below can run:
    os.environ["CBORG_API_KEY"] = saved_terminal_key if saved_terminal_key else "dummy-offline-demo-key"

    print("\n=== 3. Why `timeout=300.0` Matters + One `client` Reaching Multiple Vendors ===")
    impatient_client = build_gateway_client(timeout_s=30.0)
    try:
        impatient_client.chat.completions.create(
            model="lbl/gemma-4-thinking",
            messages=[{"role": "user", "content": "Check hazard."}],
        )
    except TimeoutError as exc:
        print(f"  30s timeout hung up too early -> {exc}")

    patient_client = build_gateway_client(timeout_s=300.0)
    for model_name in [COMMERCIAL_MODELS[0], COMMERCIAL_MODELS[2], LBL_OPEN_MODELS[1]]:
        reply_obj = patient_client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": "Check hazard."}],
        )
        # Convert the SDK object into a normal Python dictionary (explained in full in Script 2):
        raw = reply_obj.model_dump()
        answer_text = raw["choices"][0]["message"]["content"]
        print(f"  300s client -> {model_name:<28} -> \"{answer_text}\"")

    print(
        "\n[KEY TAKEAWAY] A `client` is just your Python messenger to a remote AI `server`. By changing "
        "`base_url` and setting `timeout=300.0`, one `client.chat.completions` tool evaluates any vendor's thinking model!"
    )
