#!/usr/bin/env python3
"""Run an exported LM-KBC prompt pack against an OpenAI-compatible endpoint.

Environment:
  LMKBC_API_BASE  e.g. https://openrouter.ai/api/v1
  LMKBC_API_KEY   API key for hosted endpoints
  LMKBC_MODEL     optional model override; prompt-pack model is used otherwise

SCADS/TUD:AI convenience aliases:
  SCADS_API_BASE  optional; defaults to https://llm.scads.ai/v1 when a SCADS key is present
  SCADS_API_KEY   API key alias, used only if LMKBC_API_KEY is unset
  SCADSAI_API_KEY API key alias, used only if LMKBC_API_KEY and SCADS_API_KEY are unset

Unlike run_chat_experiment.py, this writes one JSONL response per completed
request and supports --resume, which is safer for paid hosted APIs.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import signal
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from lmkbc_utils import read_jsonl


SCADS_DEFAULT_API_BASE = "https://llm.scads.ai/v1"


def timeout_handler(signum: int, frame: Any) -> None:
    raise TimeoutError("request hard timeout")


def completed_request_ids(output: Path) -> set[str]:
    if not output.exists():
        return set()
    completed = set()
    with output.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            request_id = row.get("request_id")
            if isinstance(request_id, str):
                completed.add(request_id)
    return completed


def first_env(*names: str) -> str:
    for name in names:
        value = os.environ.get(name, "")
        if value:
            return value
    return ""


def resolve_endpoint_env() -> tuple[str, str, str]:
    api_key = first_env("LMKBC_API_KEY", "SCADS_API_KEY", "SCADSAI_API_KEY")
    base_url = first_env("LMKBC_API_BASE", "SCADS_API_BASE")
    if not base_url and first_env("SCADS_API_KEY", "SCADSAI_API_KEY"):
        base_url = SCADS_DEFAULT_API_BASE
    env_model = os.environ.get("LMKBC_MODEL", "")
    return base_url, api_key, env_model


def endpoint_request(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
    timeout: int,
    extra_headers: dict[str, str],
    extra_body: dict[str, Any],
) -> tuple[str, str, Any, dict[str, Any]]:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        **extra_body,
    }
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json", **extra_headers}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=data,
        headers=headers,
        method="POST",
    )
    use_hard_timeout = threading.current_thread() is threading.main_thread()
    if use_hard_timeout:
        previous_handler = signal.getsignal(signal.SIGALRM)
        signal.signal(signal.SIGALRM, timeout_handler)
        signal.setitimer(signal.ITIMER_REAL, timeout)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
    finally:
        if use_hard_timeout:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous_handler)
    choice = body["choices"][0]
    message = choice["message"]
    content = message.get("content")
    reasoning = message.get("reasoning", message.get("reasoning_content", ""))
    metadata = {
        "response_id": body.get("id"),
        "response_model": body.get("model"),
        "provider": body.get("provider"),
        "usage": body.get("usage"),
        "created": body.get("created"),
    }
    return (
        content if isinstance(content, str) else "",
        reasoning if isinstance(reasoning, str) else "",
        choice.get("logprobs"),
        {key: value for key, value in metadata.items() if value is not None},
    )


def run_with_retries(
    *,
    base_url: str,
    api_key: str,
    model: str,
    request: dict[str, Any],
    temperature: float,
    max_tokens: int,
    timeout: int,
    retries: int,
    retry_sleep: float,
    extra_headers: dict[str, str],
    extra_body: dict[str, Any],
) -> tuple[str, str, Any, dict[str, Any], int]:
    last_error = ""
    for attempt in range(1, retries + 2):
        try:
            raw, reasoning, logprobs, provider_metadata = endpoint_request(
                base_url,
                api_key,
                model,
                request["messages"],
                temperature,
                max_tokens,
                timeout,
                extra_headers,
                extra_body,
            )
            return raw, reasoning, logprobs, provider_metadata, attempt
        except urllib.error.HTTPError as exc:
            last_error = f"HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')}"
        except Exception as exc:  # noqa: BLE001
            last_error = f"{type(exc).__name__}: {exc}"
        if attempt <= retries:
            time.sleep(retry_sleep)
    raise RuntimeError(last_error)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt_pack", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model", default="")
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument(
        "--top-p",
        type=float,
        default=None,
        help="Optional nucleus-sampling value sent explicitly to the provider.",
    )
    parser.add_argument("--max-tokens", type=int, default=0)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--retry-sleep", type=float, default=5.0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Write an empty raw response with error metadata instead of stopping after exhausted retries.",
    )
    parser.add_argument(
        "--disable-fallbacks",
        action="store_true",
        help="Send disable_fallbacks=true for LiteLLM-compatible providers such as SCADS/TUD:AI.",
    )
    parser.add_argument(
        "--require-parameters",
        action="store_true",
        help="For OpenRouter, route only to providers that support every requested parameter.",
    )
    parser.add_argument(
        "--no-provider-fallbacks",
        action="store_true",
        help="For OpenRouter, set provider.allow_fallbacks=false.",
    )
    parser.add_argument(
        "--provider-order",
        action="append",
        default=[],
        help="OpenRouter provider name; repeat to set an explicit provider.order list.",
    )
    parser.add_argument("--logprobs", action="store_true", help="Request and persist completion token log-probabilities.")
    parser.add_argument("--top-logprobs", type=int, default=0, help="Number of alternative tokens to request per position.")
    parser.add_argument(
        "--disable-reasoning",
        action="store_true",
        help="Request reasoning-disabled inference on providers that support OpenRouter's reasoning parameter.",
    )
    parser.add_argument(
        "--reasoning-effort",
        choices=["minimal", "low", "medium", "high", "xhigh"],
        help="Request an OpenRouter reasoning effort for models with mandatory or optional reasoning.",
    )
    parser.add_argument("--seed", type=int, help="Optional provider-side sampling seed.")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Bounded concurrent requests; responses are still written in prompt-pack order.",
    )
    args = parser.parse_args()

    base_url, api_key, env_model = resolve_endpoint_env()
    if not base_url:
        raise SystemExit("Set LMKBC_API_BASE, or set SCADS_API_KEY/SCADSAI_API_KEY for the default SCADS base URL.")

    requests = read_jsonl(args.prompt_pack)
    if args.offset:
        requests = requests[args.offset :]
    if args.limit:
        requests = requests[: args.limit]
    if not requests:
        raise SystemExit("No requests to run.")

    model = args.model or env_model or requests[0].get("model")
    if not model:
        raise SystemExit("Set LMKBC_MODEL, pass --model, or include model in the prompt pack.")

    output = args.output or args.prompt_pack.with_suffix(".responses.jsonl")
    output.parent.mkdir(parents=True, exist_ok=True)
    completed = completed_request_ids(output) if args.resume else set()
    if completed:
        requests = [request for request in requests if request.get("request_id") not in completed]
        print(f"Skipping {len(completed)} completed requests from {output}", flush=True)
    if not requests:
        print("All requests already completed.", flush=True)
        return

    extra_headers = {}
    referer = os.environ.get("OPENROUTER_HTTP_REFERER")
    title = os.environ.get("OPENROUTER_APP_TITLE")
    if referer:
        extra_headers["HTTP-Referer"] = referer
    if title:
        extra_headers["X-Title"] = title
    extra_body = {"disable_fallbacks": True} if args.disable_fallbacks else {}
    provider = {}
    if args.require_parameters:
        provider["require_parameters"] = True
    if args.no_provider_fallbacks:
        provider["allow_fallbacks"] = False
    if args.provider_order:
        provider["order"] = args.provider_order
    if provider:
        extra_body["provider"] = provider
    if args.logprobs:
        extra_body["logprobs"] = True
        if args.top_logprobs:
            extra_body["top_logprobs"] = args.top_logprobs
    if args.disable_reasoning and args.reasoning_effort:
        raise SystemExit("--disable-reasoning and --reasoning-effort are mutually exclusive")
    if args.disable_reasoning:
        extra_body["reasoning"] = {"enabled": False}
    elif args.reasoning_effort:
        extra_body["reasoning"] = {"effort": args.reasoning_effort}
    if args.seed is not None:
        extra_body["seed"] = args.seed
    if args.top_p is not None:
        if not 0 < args.top_p <= 1:
            raise SystemExit("--top-p must be greater than 0 and at most 1")
        extra_body["top_p"] = args.top_p

    if args.workers < 1:
        raise SystemExit("--workers must be at least 1")

    def execute(request: dict[str, Any]) -> tuple[dict[str, Any], float, int, str]:
        temperature = args.temperature
        if temperature is None:
            temperature = float(request.get("temperature") or 0.0)
        max_tokens = args.max_tokens or int(request.get("max_tokens") or 512)
        started = time.time()
        error = ""
        try:
            raw, reasoning, logprobs, provider_metadata, attempts = run_with_retries(
                base_url=base_url,
                api_key=api_key,
                model=str(model),
                request=request,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=args.timeout,
                retries=args.retries,
                retry_sleep=args.retry_sleep,
                extra_headers=extra_headers,
                extra_body=extra_body,
            )
        except RuntimeError as exc:
            if not args.continue_on_error:
                raise
            raw = ""
            reasoning = ""
            logprobs = None
            provider_metadata = {}
            attempts = args.retries + 1
            error = str(exc)
        elapsed = time.time() - started
        row = {
            **{key: value for key, value in request.items() if key != "messages"},
            "raw": raw,
            "model": str(model),
            "elapsed_sec": round(elapsed, 3),
            "attempts": attempts,
            "inference_parameters": {
                "temperature": temperature,
                "max_tokens": max_tokens,
                "top_p": args.top_p,
                "seed": args.seed,
                "reasoning_disabled": args.disable_reasoning,
                "reasoning_effort": args.reasoning_effort,
                "provider_fallbacks_disabled": args.no_provider_fallbacks,
            },
        }
        if error:
            row["error"] = error
        if reasoning:
            row["reasoning"] = reasoning
        if logprobs is not None:
            row["logprobs"] = logprobs
        if provider_metadata:
            row["provider_metadata"] = provider_metadata
        return row, elapsed, attempts, error

    mode = "a" if args.resume else "w"
    with output.open(mode, encoding="utf-8") as handle:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
            results = executor.map(execute, requests)
            for index, (request, result) in enumerate(zip(requests, results, strict=True), start=1):
                row, elapsed, attempts, error = result
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
                print(
                    f"[{index}/{len(requests)}] {request['Relation']} | "
                    f"{request['SubjectEntity']} | {elapsed:.1f}s | attempts={attempts}"
                    + (f" | error={error[:80]}" if error else ""),
                    flush=True,
                )


if __name__ == "__main__":
    main()
