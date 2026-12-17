"""
SHA-256 Fingerprints ("Provenance"), Model Snapshots, Sidecar Metadata & UTF-8 JSON:

You will learn the origin of jargons like: "cryptographic SHA-256 hash", "data provenance", "silent
checkpoint drift" (`resolved_model`), "denormalized" per-row metadata vs. "sidecar metadata"
(`<out>.meta.json`), "UTC" / "ISO 8601", "ASCII" vs. "UTF-8", and "fallback serializer"
(`default=str`).

Problem: Multi-day runs can silently mix answers from edited prompt files, modified code, or updated
cloud models; default `json.dumps()` mangles chemistry symbols (`°C`, `LiFePO₄`, `→`) and crashes on
custom objects; and repeating `run_meta` on every line trades disk space for self-contained merges.

Fix: Stamp SHA-256 fingerprints, generation settings, UTC time, and `resolved_model` onto rows (or a
`<out>.meta.json` sidecar on huge sweeps), and serialize with `ensure_ascii=False, default=str`.
"""

from __future__ import annotations  # Enables modern type-hint syntax across Python 3.9+

import hashlib
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path


def file_sha256(path: Path) -> str:
    # MOTIVATION: Because evaluation sweeps often span multiple days while someone fixes a typo in `prompts.jsonl` or edits the evaluation script, recording only the filename (`"prompts.jsonl"`) cannot prove later that row #1 and row #4,000 were generated from the exact same file wording and code!
    # Feeding a file's raw bytes into `hashlib.sha256` computes a unique 64-character mathematical fingerprint that scrambles completely if even one comma or space changes. In reproducible-science jargon, a one-way digital fingerprint is a "cryptographic SHA-256 hash", used to track "data provenance" (documented proof of origin).
    # CONTEXT ON INNER WORKINGS: Think of SHA-256 like a tamper-evident wax seal: you cannot reverse the 64 characters back into the original file, and two different versions of a prompt file will never share the same seal—so even an uncommitted 1-character edit on a cluster scratch disk is caught immediately!
    # USAGE DOWN THE LINE: Before plotting final benchmark numbers, checking that `prompts_sha256` and `script_sha256` have only 1 unique value across the entire file proves zero mid-run tampering or drift.
    raw_bytes = path.read_bytes()
    return hashlib.sha256(raw_bytes).hexdigest()


def build_provenance_record(
    prompts_path: Path, script_path: Path, requested_model: str, raw_api_response: dict
) -> tuple[dict, dict, dict]:
    run_meta = {
        "prompts_file": prompts_path.name,
        "prompts_sha256": file_sha256(prompts_path),
        "script_sha256": file_sha256(script_path),
        # Explicitly log generation settings sent (None = provider default) so readers aren't left guessing:
        "sent_params": {"temperature": None, "max_completion_tokens": None, "cache_bypass": True},
    }

    answer_text = raw_api_response["choices"][0]["message"]["content"]

    # MOTIVATION: Because AI companies quietly update general model nicknames (like `"gemini-4-carbon-high"`) behind the scenes to point at newer builds, recording only the model name you asked for hides mid-week model upgrades that can shift benchmark scores overnight!
    # Saving `raw_api_response.get("model")` as `resolved_model` right beside the requested `model` logs the exact dated snapshot string returned by the server. In ML benchmarking jargon, tracking the concrete backend build behind a rolling alias detects "silent checkpoint drift".
    # CONTEXT ON INNER WORKINGS: Requesting `"gemini-4-carbon-high"` is like ordering "today's edition of the newspaper", whereas the server's `"model"` reply field prints the exact issue date on the masthead (`"gemini-4-carbon-high-2026-11-15"`)—exposing immediately if Monday's trials and Thursday's trials were answered by different weights!
    # USAGE DOWN THE LINE: Grouping your final dataset by `(model, resolved_model)` verifies that no provider quietly swapped model checkpoints halfway through your 5-trial sweep.
    slim_row = {
        # MOTIVATION: Because local computer clocks jump forward or backward during Daylight Saving Time and disagree between a laptop in California and a cluster in Virginia, stamping rows with local wall-clock time scrambles event order and makes matching errors against provider outage logs a headache!
        # Calling `datetime.now(timezone.utc).isoformat()` stamps every row using one global reference clock formatted as standard year-first text (`"2026-11-30T14:30:00+00:00"`). In timekeeping jargon, this single planet-wide scientific clock is "UTC" ("Coordinated Universal Time", with zero Daylight Saving jumps), formatted in "ISO 8601" notation.
        # CONTEXT ON INNER WORKINGS: Because ISO 8601 orders units from largest to smallest (`YYYY-MM-DDTHH:MM:SS`) with a fixed `+00:00` UTC offset, simple alphabetical sorting of timestamp strings sorts rows in exact physical time order—even when merging runs collected across different machines and timezones!
        # USAGE DOWN THE LINE: Pairing `timestamp_utc` with `resolved_model` lets you pinpoint the exact hour a provider rolled out a new model snapshot or hit a rate-limit slowdown.
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": requested_model,
        "resolved_model": raw_api_response.get("model"),
        "final_answer": answer_text,
        "raw_extra": raw_api_response.get("sdk_timestamp_obj"),
    }

    # MOTIVATION: Because pasting the exact same `run_meta` dictionary onto all 50,000 lines of a large `.jsonl` file repeats megabytes of identical text, yet moving `run_meta` out can leave rows orphaned when you combine multiple `.jsonl` files, you should understand both embedded and sidecar metadata layouts!
    # Copying `slim_row` and attaching `"run_meta": run_meta` directly onto every row makes each line 100% self-contained, whereas writing `run_meta` once into `<out>.meta.json` beside `slim_row` lines shrinks disk size. In data-engineering jargon, repeating shared context on every row is "denormalization", while saving it once in a companion file riding beside the main output (named after a motorcycle's sidecar!) is "sidecar metadata".
    # CONTEXT ON INNER WORKINGS: Why repeat `run_meta` on every line despite the extra kilobytes? Because sweeps often get resumed after a bug fix or merged via `cat part1.jsonl part2.jsonl > combined.jsonl`—with per-row `run_meta`, line 1 remembers Monday's `script_sha256` and line 2,000 remembers Wednesday's `script_sha256`, whereas a single `.meta.json` sidecar gets overwritten on rerun unless you tag rows with a `run_id`!
    # USAGE DOWN THE LINE: Keep per-row `run_meta` for worry-free merged files on normal sweeps, or write a `<out>.meta.json` sidecar (keyed by `run_id`) if scratch disk space is tight on massive runs.
    embedded_row = dict(slim_row)  # Separate copy so adding "run_meta" doesn't alter slim_row in place
    embedded_row["run_meta"] = run_meta
    return embedded_row, slim_row, run_meta


def serialize_jsonl_line(record: dict) -> str:
    return json.dumps(
        record,
        # MOTIVATION: Because Python's default `json.dumps()` escapes every non-English or scientific character (`700 °C`, `LiFePO₄`, `→`, `μL`) into cryptic `\u00b0C` codes, default JSON saving turns chemistry answers into hard-to-read gibberish when you open `.jsonl` logs!
        # Passing `ensure_ascii=False` tells Python to write real scientific symbols directly instead of forcing 1960s English-only escape codes. In text-encoding jargon, the 1960s 128-character English-only alphabet is "ASCII", whereas modern universal symbol encoding covering math, chemistry, and all world scripts is "UTF-8".
        # CONTEXT ON INNER WORKINGS: Python's `json` module still defaults to `ensure_ascii=True` for backward compatibility with decades-old 7-bit mailers and terminals that corrupted non-English bytes; because we open and save all `.jsonl` files with `encoding="utf-8"`, storing raw UTF-8 symbols is 100% standard, smaller on disk, and searchable with `grep "LiFePO₄"`!
        # USAGE DOWN THE LINE: Every line written to our output `.jsonl` file uses `ensure_ascii=False` so domain experts can inspect raw chemistry formulas and units directly.
        ensure_ascii=False,
        # MOTIVATION: Because `json.dumps()` only natively understands basic types (`dict`, `list`, `str`, `int`, `float`, `bool`, `None`), one stray Python `datetime` or custom exception object tucked inside a raw debug field crashes your writer with `TypeError` *after* you already paid for the API call!
        # Passing `default=str` gives `json.dumps()` a safety fallback that converts any unfamiliar Python object into its readable text string instead of crashing. In data-serialization jargon, converting in-memory objects into storable text is "JSON serialization", and `default=str` provides a "fallback serializer".
        # CONTEXT ON INNER WORKINGS: Python calls `default=...` *only* when it hits an object it doesn't recognize—so normal strings, numbers, booleans, and dictionaries serialize untouched with exact JSON types, while unexpected objects like `datetime(2026, 11, 30, ...)` turn safely into `"2026-11-30 00:00:00+00:00"`!
        # USAGE DOWN THE LINE: Every `.jsonl` append in the sweep writer includes `default=str` so unexpected vendor metadata or error objects can never throw away a completed model response.
        default=str,
    )


if __name__ == "__main__":
    # Create a self-cleaning scratch folder so this demo leaves no temporary files behind:
    with tempfile.TemporaryDirectory() as tmp_folder:
        p_file = Path(tmp_folder) / "prompts.jsonl"
        p_file.write_text('{"scenario_id": "s1", "prompt": "Synthesize LiFePO₄ at 350 °C"}\n', encoding="utf-8")

        # Simulated server reply matching OpenAI's `choices[0]["message"]["content"]` layout,
        # plus a Python `datetime` object that would crash plain `json.dumps()` without `default=str`:
        simulated_reply = {
            "model": "gemini-4-carbon-high-2026-11-15",
            "choices": [{"message": {"content": "Reaction: LiFePO₄ → olivine structure at 700 °C (ΔH < 0)."}}],
            "sdk_timestamp_obj": datetime(2026, 11, 30, tzinfo=timezone.utc),
        }

        # Note: `__file__` is a built-in Python variable pointing to this current `.py` script file:
        row_before, slim_before, meta_v1 = build_provenance_record(
            p_file, Path(__file__), "gemini-4-carbon-high", simulated_reply
        )

        # Edit just a single period ('.') into the prompt file to watch SHA-256 catch the change:
        p_file.write_text('{"scenario_id": "s1", "prompt": "Synthesize LiFePO₄ at 350 °C."}\n', encoding="utf-8")
        row_after, slim_after, meta_v2 = build_provenance_record(
            p_file, Path(__file__), "gemini-4-carbon-high", simulated_reply
        )

        print("=== 1. Adding Just One Period ('.') Completely Flips the SHA-256 Fingerprint ===")
        print(f"  Before edit : {row_before['run_meta']['prompts_sha256']}")
        print(f"  After  edit : {row_after['run_meta']['prompts_sha256']}\n")

        print("=== 2. Default `json.dumps` (ASCII) vs. Chemistry-Safe `ensure_ascii=False` (UTF-8) ===")
        answer_str = simulated_reply["choices"][0]["message"]["content"]
        print("  Default json.dumps :", json.dumps({"final_answer": answer_str}))
        print("  Clean UTF-8 JSON   :", serialize_jsonl_line(row_before), "\n")

        # Estimate total disk size across a 4,000-question benchmark sweep (1 KB = 1,024 bytes):
        embedded_kb = (len(serialize_jsonl_line(row_before)) * 4000) / 1024
        sidecar_kb = (len(serialize_jsonl_line(slim_before)) * 4000 + len(json.dumps(meta_v1))) / 1024
        print("=== 3. Per-Row Embedded `run_meta` vs. `<out>.meta.json` Sidecar (4,000 Rows) ===")
        print(f"  Per-row embedded `run_meta`   : {embedded_kb:6.1f} KB -> Bulkier, but safe when merging multi-day JSONLs!")
        print(f"  Slim rows + `<out>.meta.json` : {sidecar_kb:6.1f} KB -> Smaller footprint, best paired with a `run_id` key!")

        print(
            "\n[KEY TAKEAWAY] Check `resolved_model` and `prompts_sha256` before analyzing results—per-row `run_meta` "
            "keeps merged sweeps self-describing, while a `<out>.meta.json` sidecar saves space on massive runs!"
        )
