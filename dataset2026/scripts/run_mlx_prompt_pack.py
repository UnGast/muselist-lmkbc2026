#!/usr/bin/env python3
"""Run an exported LM-KBC prompt pack with mlx-lm."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

from lmkbc_utils import ROOT, read_jsonl


THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_thinking(text: str) -> str:
    return THINK_RE.sub("", text).strip()


def request_seed(base_seed: int, request_id: str) -> int:
    payload = f"{base_seed}:{request_id}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def render_prompt(tokenizer: Any, messages: list[dict[str, str]], enable_thinking: bool) -> str | list[int]:
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )

    parts = []
    for message in messages:
        role = message.get("role", "user").upper()
        content = message.get("content", "")
        parts.append(f"{role}:\n{content}")
    parts.append("ASSISTANT:\n")
    return "\n\n".join(parts)


def run_request(
    model: Any,
    tokenizer: Any,
    request: dict[str, Any],
    default_max_tokens: int,
    sampler: Any,
    verbose: bool,
    enable_thinking: bool,
    keep_thinking: bool,
    base_seed: int | None,
) -> dict[str, Any]:
    seed = request_seed(base_seed, str(request["request_id"])) if base_seed is not None else None
    if seed is not None:
        mx.random.seed(seed)
    prompt = render_prompt(tokenizer, request["messages"], enable_thinking)
    max_tokens = int(request.get("max_tokens") or default_max_tokens)
    started = time.time()
    raw = generate(
        model,
        tokenizer,
        prompt=prompt,
        max_tokens=max_tokens,
        sampler=sampler,
        verbose=verbose,
    )
    elapsed = time.time() - started
    parsed_raw = raw or ""
    if not keep_thinking:
        parsed_raw = strip_thinking(parsed_raw)
    return {
        **{key: value for key, value in request.items() if key != "messages"},
        "raw": parsed_raw,
        "raw_generation": raw or "",
        "elapsed_sec": round(elapsed, 3),
        "random_seed": seed,
    }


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt_pack", type=Path)
    parser.add_argument("--model", default="", help="MLX model path or Hugging Face repo")
    parser.add_argument("--revision", default="", help="Pinned Hugging Face model revision")
    parser.add_argument("--adapter-path", type=Path, help="Optional MLX LoRA/DoRA adapter directory")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-tokens", type=int, default=0, help="Override missing per-request max_tokens")
    parser.add_argument("--temperature", type=float, default=None, help="Override prompt-pack temperature")
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--resume", action="store_true", help="Append to output and skip completed request_ids")
    parser.add_argument("--seed", type=int, help="Base seed; each request receives a stable derived seed")
    parser.add_argument("--enable-thinking", action="store_true", help="Allow Qwen3-style thinking traces")
    parser.add_argument("--keep-thinking", action="store_true", help="Keep thinking traces in the raw field")
    parser.add_argument("--verbose-generation", action="store_true")
    args = parser.parse_args()

    requests = read_jsonl(args.prompt_pack)
    if args.offset:
        requests = requests[args.offset :]
    if args.limit:
        requests = requests[: args.limit]
    if not requests:
        raise SystemExit("No requests to run.")

    model_id = args.model or requests[0].get("model")
    if not model_id:
        raise SystemExit("Model must be supplied with --model or in the prompt pack.")

    default_max_tokens = args.max_tokens or int(requests[0].get("max_tokens") or 512)
    temperature = args.temperature
    if temperature is None:
        temperature = float(requests[0].get("temperature") or 0.0)
    sampler = make_sampler(temp=temperature, top_p=args.top_p if temperature > 0 else 0.0)

    output = args.output or args.prompt_pack.with_suffix(".responses.jsonl")
    output.parent.mkdir(parents=True, exist_ok=True)
    completed = completed_request_ids(output) if args.resume else set()
    if completed:
        requests = [request for request in requests if request.get("request_id") not in completed]
        print(f"Skipping {len(completed)} completed requests from {output}")
    if not requests:
        print("All requests already completed.")
        return

    revision = args.revision or None
    print(f"Loading {model_id} revision={revision or 'default'}...")
    model, tokenizer = load(
        model_id,
        revision=revision,
        adapter_path=str(args.adapter_path) if args.adapter_path else None,
    )
    print(f"Running {len(requests)} requests -> {output}")

    mode = "a" if args.resume else "w"
    with output.open(mode, encoding="utf-8") as handle:
        for index, request in enumerate(requests, start=1):
            response = run_request(
                model,
                tokenizer,
                request,
                default_max_tokens,
                sampler,
                args.verbose_generation,
                args.enable_thinking,
                args.keep_thinking,
                args.seed,
            )
            response["model"] = model_id
            response["model_revision"] = revision
            handle.write(json.dumps(response, ensure_ascii=False) + "\n")
            handle.flush()
            print(
                f"[{index}/{len(requests)}] {request['Relation']} | "
                f"{request['SubjectEntity']} | {response['elapsed_sec']}s"
            )


if __name__ == "__main__":
    main()
