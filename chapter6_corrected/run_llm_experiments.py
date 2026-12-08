"""Run the provenance-preserving corrected Chapter 6 LLM experiment.

This module makes no GNN, saliency, or graph changes. It consumes the frozen
corrected evidence and grounded prompts and writes to a new experiment folder.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from src.llm_explain import (
    DEFAULT_EXPLAINER_SYSTEM_PROMPT,
    DEFAULT_JUDGE_SYSTEM_PROMPT,
    JUDGE_SCHEMA,
    JUDGE_SCORE_RUBRIC,
    _openrouter_compatible_schema,
    _validate_judgement,
    build_judge_prompt,
)


CASE_IDS = ("DB00780", "DB01142")
SCORE_FIELDS = tuple(JUDGE_SCORE_RUBRIC)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_dotenv(path: Path) -> None:
    """Load missing keys from a simple .env file without exposing values."""
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key and key not in os.environ:
            os.environ[key] = value.strip().strip('"').strip("'")


def git_value(*args: str) -> str | None:
    result = subprocess.run(
        ["git", *args], capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else None


OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_PROVIDER_ROUTING = {
    "zdr": True,
    "data_collection": "deny",
}


def response_text(response: Any) -> str:
    choices = getattr(response, "choices", None)
    text = choices[0].message.content if choices else None
    if not isinstance(text, str) or not text.strip():
        raise RuntimeError("OpenRouter returned no text completion")
    return text.strip()


def call_response(client: Any, *, model: str, system: str, user: str,
                  schema: Mapping[str, Any] | None = None,
                  failure_path: Path | None = None,
                  max_completion_tokens: int = 4096) -> tuple[Any, dict[str, Any]]:
    request: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "extra_body": {
            "provider": {
                **OPENROUTER_PROVIDER_ROUTING,
                "require_parameters": schema is not None,
            }
        },
        "max_completion_tokens": max_completion_tokens,
    }
    if schema is not None:
        request["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": schema["name"],
                "strict": schema.get("strict", True),
                "schema": _openrouter_compatible_schema(schema["schema"]),
            },
        }
    started = datetime.now(timezone.utc)
    monotonic_start = time.perf_counter()
    try:
        response = client.chat.completions.create(**request)
    except Exception as exc:
        finished = datetime.now(timezone.utc)
        failure = {
            "started_at_utc": started.isoformat(),
            "finished_at_utc": finished.isoformat(),
            "elapsed_seconds": time.perf_counter() - monotonic_start,
            "exception_type": type(exc).__name__,
            "status_code": getattr(exc, "status_code", None),
            "request_id": getattr(exc, "request_id", None),
            "error_code": getattr(exc, "code", None),
            "message": str(exc),
            "request_parameters": {
                "model": model,
                "temperature": "omitted (historical client behavior; API/model default)",
                "reasoning": "omitted (API/model default)",
                "structured_output": schema is not None,
                "provider_routing": request["extra_body"]["provider"],
                "max_completion_tokens": max_completion_tokens,
            },
        }
        if failure_path is not None:
            write_json(failure_path, failure)
        raise
    finished = datetime.now(timezone.utc)
    metadata = {
        "started_at_utc": started.isoformat(),
        "finished_at_utc": finished.isoformat(),
        "elapsed_seconds": time.perf_counter() - monotonic_start,
        "request_parameters": {
            "model": model,
            "temperature": "omitted (historical client behavior; API/model default)",
            "reasoning": "omitted (API/model default)",
            "structured_output": schema is not None,
            "provider_routing": request["extra_body"]["provider"],
            "max_completion_tokens": max_completion_tokens,
        },
    }
    return response, metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-dir", type=Path,
        default=Path("Output/Chapter6Corrected/final_seed0_v2/corrected_explanations"),
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("Output/Chapter6Corrected/final_seed0_v2/llm_experiments/historical_comparison_v1"),
    )
    parser.add_argument("--explainer-model", default="openai/gpt-5.6-luna")
    parser.add_argument("--judge-model", default="openai/gpt-5.6-terra")
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--max-completion-tokens", type=int, default=4096)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.repetitions != 1:
        raise ValueError("The artifact-supported historical comparison has exactly one repetition")
    load_dotenv(Path(".env"))
    if not os.getenv("OPENROUTER_API_KEY"):
        raise RuntimeError("OPENROUTER_API_KEY is required")
    from openai import OpenAI

    client = OpenAI(
        base_url=OPENROUTER_BASE_URL,
        api_key=os.environ["OPENROUTER_API_KEY"],
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "run_manifest.json"
    if manifest_path.exists():
        previous_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if "api_provider" not in previous_manifest:
            preserved_path = args.output_dir / "direct_openai_attempt_run_manifest.json"
            if not preserved_path.exists():
                shutil.copyfile(manifest_path, preserved_path)
    available_models = {model.id for model in client.models.list().data}
    requested_models = {args.explainer_model, args.judge_model}
    missing_models = sorted(requested_models - available_models)
    availability = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "endpoint": f"{OPENROUTER_BASE_URL}/models",
        "requested_models": sorted(requested_models),
        "available": not missing_models,
        "missing_models": missing_models,
    }
    write_json(args.output_dir / "openrouter_model_availability.json", availability)
    if missing_models:
        raise RuntimeError(
            "Exact OpenRouter models unavailable; no requests sent: "
            + ", ".join(missing_models)
        )
    run_manifest = {
        "experiment": "corrected Chapter 6 historical LLM comparison",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "api_provider": "OpenRouter",
        "api_endpoint": OPENROUTER_BASE_URL,
        "api_protocol": "OpenAI-compatible Chat Completions",
        "api_key_environment_variable": "OPENROUTER_API_KEY",
        "provider_routing": OPENROUTER_PROVIDER_ROUTING,
        "model_availability": availability,
        "case_ids": list(CASE_IDS),
        "explainer_model_requested": args.explainer_model,
        "judge_model_requested": args.judge_model,
        "repetitions_per_case": args.repetitions,
        "temperature": "omitted (historical client behavior; API/model default)",
        "max_completion_tokens": args.max_completion_tokens,
        "historical_configuration_changes": [
            "Corrected case studies and grounded evidence replace historical Alzheimer inputs.",
            "Full raw API responses and execution metadata are retained; historical files did not retain them.",
            "OpenRouter max_completion_tokens is explicitly capped at 4096 to avoid its default 65536-token affordability reservation; historical calls omitted this parameter.",
        ],
        "git_head": git_value("rev-parse", "HEAD"),
        "git_status_short_before": git_value("status", "--short"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "openai_package": importlib.metadata.version("openai"),
        "prompt_contract": {
            "explainer_system": DEFAULT_EXPLAINER_SYSTEM_PROMPT,
            "judge_system": DEFAULT_JUDGE_SYSTEM_PROMPT,
            "judge_schema": JUDGE_SCHEMA,
        },
    }
    write_json(manifest_path, run_manifest)

    summary_rows: list[dict[str, Any]] = []
    for case_id in CASE_IDS:
        case_input = args.input_dir / case_id
        case_output = args.output_dir / case_id / "repetition_01"
        result_path = case_output / "result.json"
        if result_path.exists() and not args.force:
            result = json.loads(result_path.read_text(encoding="utf-8"))
        else:
            evidence_path = case_input / "explanatory_subgraph.json"
            prompt_path = case_input / "llm_explanation_prompt.txt"
            evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
            explainer_user = prompt_path.read_text(encoding="utf-8")
            case_output.mkdir(parents=True, exist_ok=True)
            (case_output / "explainer_system_prompt.txt").write_text(
                DEFAULT_EXPLAINER_SYSTEM_PROMPT + "\n", encoding="utf-8"
            )
            (case_output / "explainer_user_prompt.txt").write_text(explainer_user, encoding="utf-8")
            raw_explainer_path = case_output / "raw_explainer_response.json"
            explanation_path = case_output / "explanation.txt"
            explainer_execution_path = case_output / "explainer_execution.json"
            if raw_explainer_path.exists() and explanation_path.exists():
                raw_explainer = json.loads(raw_explainer_path.read_text(encoding="utf-8"))
                explanation = explanation_path.read_text(encoding="utf-8").strip()
                explainer_meta = (
                    json.loads(explainer_execution_path.read_text(encoding="utf-8"))
                    if explainer_execution_path.exists()
                    else {"recovered_from_partial_run": True}
                )
                explainer_model_returned = raw_explainer.get("model")
                explainer_response_id = raw_explainer.get("id")
            else:
                explainer_response, explainer_meta = call_response(
                    client, model=args.explainer_model,
                    system=DEFAULT_EXPLAINER_SYSTEM_PROMPT, user=explainer_user,
                    failure_path=case_output / "openrouter_explainer_request_failure.json",
                    max_completion_tokens=args.max_completion_tokens,
                )
                raw_explainer = explainer_response.model_dump(mode="json")
                write_json(raw_explainer_path, raw_explainer)
                write_json(explainer_execution_path, explainer_meta)
                explanation = response_text(explainer_response)
                explanation_path.write_text(explanation + "\n", encoding="utf-8")
                explainer_model_returned = getattr(explainer_response, "model", None)
                explainer_response_id = getattr(explainer_response, "id", None)

            judge_user = build_judge_prompt(evidence, explanation)
            (case_output / "judge_system_prompt.txt").write_text(
                DEFAULT_JUDGE_SYSTEM_PROMPT + "\n", encoding="utf-8"
            )
            (case_output / "judge_user_prompt.txt").write_text(judge_user, encoding="utf-8")
            judge_response, judge_meta = call_response(
                client, model=args.judge_model,
                system=DEFAULT_JUDGE_SYSTEM_PROMPT, user=judge_user, schema=JUDGE_SCHEMA,
                failure_path=case_output / "openrouter_judge_request_failure.json",
                max_completion_tokens=args.max_completion_tokens,
            )
            write_json(case_output / "raw_judge_response.json", judge_response.model_dump(mode="json"))
            write_json(case_output / "judge_execution.json", judge_meta)
            judgement = json.loads(response_text(judge_response))
            _validate_judgement(judgement)
            result = {
                "case_id": case_id,
                "repetition": 1,
                "explanation": explanation,
                "judgement": judgement,
                "explainer_model_requested": args.explainer_model,
                "explainer_model_returned": explainer_model_returned,
                "judge_model_requested": args.judge_model,
                "judge_model_returned": getattr(judge_response, "model", None),
                "explainer_response_id": explainer_response_id,
                "judge_response_id": getattr(judge_response, "id", None),
                "input_hashes": {
                    "evidence_sha256": sha256_file(evidence_path),
                    "grounded_prompt_sha256": sha256_file(prompt_path),
                },
                "execution": {"explainer": explainer_meta, "judge": judge_meta},
            }
            write_json(result_path, result)
        row = {
            "case_id": case_id,
            "explainer_model": result["explainer_model_returned"],
            "judge_model": result["judge_model_returned"],
            **{field: result["judgement"][field] for field in SCORE_FIELDS},
        }
        summary_rows.append(row)

    with (args.output_dir / "scores.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    aggregate = {
        field: sum(float(row[field]) for row in summary_rows) / len(summary_rows)
        for field in SCORE_FIELDS
    }
    write_json(args.output_dir / "aggregate_scores.json", {"mean": aggregate, "n_cases": len(summary_rows)})
    print(json.dumps({"output_dir": str(args.output_dir), "scores": summary_rows}, indent=2))


if __name__ == "__main__":
    main()
