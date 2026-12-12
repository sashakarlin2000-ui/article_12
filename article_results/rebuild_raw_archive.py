"""Consolidate saved LLM run logs without making new provider calls."""

import hashlib
import json
import re
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(__file__).resolve().parent / "recovered_raw"
SOURCE_RUNS = (
    "results_real_ollama_2026-11-06",
    "results_real_ollama_gemma4_2026-11-07",
    "results_real_ollama_nemotron3_nano_2026-11-06",
    "results_real_ollama_nemotron3_ultra_2026-11-06",
)
SENSITIVE_KEY = re.compile(
    r"(api[_-]?key|access[_-]?token|authorization|client[_-]?secret|password|credential)",
    re.IGNORECASE,
)
TOKEN_VALUE = re.compile(
    r"\b(?:tc_live_[A-Za-z0-9_-]{12,}|sk-(?:proj-)?[A-Za-z0-9_-]{16,})\b"
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def assert_no_credentials(value, location):
    if isinstance(value, dict):
        for key, child in value.items():
            if SENSITIVE_KEY.search(str(key)) and child not in (None, ""):
                raise ValueError(f"Credential-like field found in {location}")
            assert_no_credentials(child, location)
    elif isinstance(value, list):
        for child in value:
            assert_no_credentials(child, location)
    elif isinstance(value, str) and TOKEN_VALUE.search(value):
        raise ValueError(f"Token-like value found in {location}")


def load_records(path):
    records = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON at {path.relative_to(ROOT)}:{line_number}"
                ) from error
            if not isinstance(record, dict):
                raise ValueError(
                    f"Expected a JSON object at {path.relative_to(ROOT)}:{line_number}"
                )
            assert_no_credentials(record, f"{path.relative_to(ROOT)}:{line_number}")
            records.append(record)
    return records


def summarize_records(records, kind):
    statuses = Counter(str(record.get("status", "missing")) for record in records)
    models = Counter(str(record.get("model", "missing")) for record in records)
    summary = {
        "records": len(records),
        "status_counts": dict(sorted(statuses.items())),
        "model_counts": dict(sorted(models.items())),
    }
    if kind == "responses":
        keys = [
            (
                record.get("date"),
                record.get("ticker"),
                record.get("retrieval_mode"),
                record.get("model"),
            )
            for record in records
        ]
        summary["unique_prediction_keys"] = len(set(keys))
        summary["duplicate_prediction_keys"] = len(keys) - len(set(keys))
        successful = [record for record in records if record.get("status") == "ok"]
        success_keys = [
            (
                record.get("date"),
                record.get("ticker"),
                record.get("retrieval_mode"),
                record.get("model"),
            )
            for record in successful
        ]
        summary["successful_unique_prediction_keys"] = len(set(success_keys))
        summary["successful_duplicate_prediction_keys"] = (
            len(success_keys) - len(set(success_keys))
        )
        coverage = {}
        for record in successful:
            group = f"{record.get('model', 'missing')}|{record.get('retrieval_mode', 'missing')}"
            coverage.setdefault(group, set()).add(
                (record.get("date"), record.get("ticker"))
            )
        summary["successful_unique_pairs_by_model_mode"] = {
            key: len(value) for key, value in sorted(coverage.items())
        }
    return summary


def write_jsonl(path, source_groups):
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for source_run, source_file, records in source_groups:
            for index, record in enumerate(records, start=1):
                row = {
                    "source_run": source_run,
                    "source_file": source_file,
                    "source_record": index,
                    "record": record,
                }
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
                count += 1
    return count


def main():
    response_groups = []
    prompt_groups = []
    sources = []

    for run_name in SOURCE_RUNS:
        run_dir = ROOT / run_name
        response_path = run_dir / "llm_responses.jsonl"
        prompt_path = run_dir / "llm" / "llm_prompts_log.jsonl"
        if not response_path.is_file() or not prompt_path.is_file():
            raise FileNotFoundError(f"Required run logs are missing from {run_name}")

        responses = load_records(response_path)
        prompts = load_records(prompt_path)
        response_relative = str(response_path.relative_to(ROOT))
        prompt_relative = str(prompt_path.relative_to(ROOT))
        response_groups.append((run_name, response_relative, responses))
        prompt_groups.append((run_name, prompt_relative, prompts))
        sources.append(
            {
                "run": run_name,
                "response_log": {
                    "path": response_relative,
                    "sha256": sha256(response_path),
                    **summarize_records(responses, "responses"),
                },
                "prompt_log": {
                    "path": prompt_relative,
                    "sha256": sha256(prompt_path),
                    **summarize_records(prompts, "prompts"),
                },
            }
        )

    OUTPUT.mkdir(parents=True, exist_ok=True)
    response_count = write_jsonl(OUTPUT / "llm_responses.jsonl", response_groups)
    prompt_count = write_jsonl(OUTPUT / "llm_prompt_logs.jsonl", prompt_groups)
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "external_model_calls_made": False,
        "sources": sources,
        "consolidated": {
            "llm_responses.jsonl": response_count,
            "llm_prompt_logs.jsonl": prompt_count,
        },
        "prompt_content_note": (
            "Prompt logs contain prompt hashes and run metadata, not full rendered "
            "prompt text. Response records retain structured input payloads."
        ),
    }
    (OUTPUT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    archive_path = OUTPUT.with_suffix(".zip")
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(OUTPUT.iterdir()):
            if path.is_file():
                archive.write(path, path.relative_to(OUTPUT.parent))
    print(
        f"Consolidated {response_count} response records and "
        f"{prompt_count} prompt-log records into {OUTPUT} and {archive_path}"
    )


if __name__ == "__main__":
    main()
