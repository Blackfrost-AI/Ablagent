"""Local HuggingFace generation and an optional OpenAI-compatible endpoint."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ablagent.errors import ValidationError
from ablagent.textutil import extract_answer_region, normalize_finish_reason


def generate_local(
    snapshot_dir: Path,
    prompt: str,
    *,
    max_new_tokens: int,
    model_and_tokenizer: tuple[Any, Any] | None = None,
) -> dict[str, Any]:
    """Greedy completion from a local HF snapshot. Lazy-imports torch."""
    import torch

    from ablagent.adapters.hf_capture import _chat_inputs, _load_model

    if model_and_tokenizer is None:
        model, tokenizer = _load_model(snapshot_dir)
    else:
        model, tokenizer = model_and_tokenizer
    encoded, _has_template = _chat_inputs(tokenizer, prompt, None)
    with torch.no_grad():
        generated = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    new_tokens = generated[0][encoded["input_ids"].shape[1] :]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    answer, reasoning = extract_answer_region(text)
    finish = "stop"
    if int(new_tokens.shape[0]) >= max_new_tokens:
        finish = "length"
    return {
        "response": text,
        "answer": answer,
        "reasoning": reasoning,
        "finish_reason": finish,
        "new_tokens": int(new_tokens.shape[0]),
    }


def generate_endpoint(
    endpoint: str,
    prompt: str,
    *,
    model: str,
    max_tokens: int,
) -> dict[str, Any]:
    """One chat completion against an OpenAI-compatible endpoint."""
    # Reuse the collector's transport so endpoint policy stays consistent.
    from benchmarks import collect

    collect.endpoint_check(endpoint)
    raw = collect.chat_completion(
        endpoint,
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": max_tokens,
        },
        {},
    )
    answer, reasoning, finish, _observed = collect.extract(raw, model)
    return {
        "response": answer,
        "answer": answer,
        "reasoning": reasoning,
        "finish_reason": normalize_finish_reason(finish) or finish,
        "new_tokens": None,
    }


def model_fingerprint(snapshot_dir: Path) -> dict[str, str]:
    """Hash a few stable snapshot files so a receipt can name the stock model."""
    import hashlib

    digest = hashlib.sha256()
    files = []
    root = Path(snapshot_dir)
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in {".safetensors", ".json"} and path.name not in {
            "config.json",
            "generation_config.json",
        }:
            continue
        payload = path.read_bytes()
        digest.update(path.name.encode())
        digest.update(hashlib.sha256(payload).digest())
        files.append(path.name)
        if len(files) >= 16:
            break
    if not files:
        raise ValidationError(f"no fingerprintable files in {snapshot_dir}")
    return {"snapshot_dir": str(root), "model_digest": "sha256:" + digest.hexdigest()}
