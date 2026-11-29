#!/usr/bin/env python3
"""Benchmark Barbet inference on Apple Silicon: PyTorch (CPU / MPS) vs MLX (float32 / bfloat16 / int8 / int4).

    python scripts/bench_mlx.py MODEL_DIR [--prompt-tokens 1024] [--new-tokens 128] [--skip-torch-cpu]

For every backend it reports prefill throughput on a long prompt, greedy
decode throughput, and how many of the greedy tokens match the PyTorch
float32 reference (the first divergence is where the two runs part ways).
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

TEXT = (
    "臺灣位於東亞，西隔臺灣海峽與歐亞大陸相望，東臨太平洋。島上山脈縱貫南北，"
    "玉山海拔三千九百五十二公尺，是東北亞的最高峰。氣候屬於亞熱帶與熱帶季風氣候，"
    "夏季多颱風，冬季東北季風帶來北部的雨水。"
)


def build_prompt(tok, n: int) -> list[int]:
    ids: list[int] = []
    while len(ids) < n:
        ids += tok.encode(TEXT, add_special_tokens=False)
    return ids[:n]


def torch_run(path: str, device: str, prompt: list[int], new_tokens: int):
    import torch
    from barbet import BarbetForCausalLM

    model = BarbetForCausalLM.from_pretrained(path, dtype=torch.float32).to(device).eval()
    sync = (lambda: torch.mps.synchronize()) if device == "mps" else (lambda: None)
    ids = torch.tensor([prompt], device=device)
    with torch.no_grad():
        model(input_ids=ids, use_cache=True)  # warm-up with the full prompt
        sync()
        t = time.perf_counter()
        out = model(input_ids=ids, use_cache=True)
        sync()
        prefill = time.perf_counter() - t
        cache, tokens = out.past_key_values, []
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
        t = time.perf_counter()
        for _ in range(new_tokens):
            tokens.append(int(nxt))
            out = model(input_ids=nxt, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            nxt = out.logits[:, -1].argmax(-1, keepdim=True)
        sync()
        decode = time.perf_counter() - t
    del model
    return prefill, decode, tokens


def mlx_run(path: str, dtype: str, bits, prompt: list[int], new_tokens: int):
    import mlx.core as mx
    from barbet.mlx import BarbetMLX, stream_generate

    model = BarbetMLX.from_pretrained(path, dtype=dtype, quantize=bits)
    # warm-up with the full prompt so kernels for every shape are built before timing
    warm = model.make_cache()
    mx.eval(model.prefill(model.embed_tokens(mx.array([prompt])), warm))
    list(stream_generate(model, prompt[:16], max_new_tokens=8, eos_token_id=[]))
    del warm
    cache = model.make_cache()
    emb = model.embed_tokens(mx.array([prompt]))
    t = time.perf_counter()
    last = model.prefill(emb, cache)
    mx.eval(last)
    prefill = time.perf_counter() - t
    # decode timing: generate from the warmed cache
    t = time.perf_counter()
    tokens = []
    tok = mx.argmax(model.logits(last), axis=-1)
    for _ in range(new_tokens):
        tokens.append(int(tok.item()))
        h = model(model.embed_tokens(tok.reshape(1, 1)), cache)[:, -1]
        tok = mx.argmax(model.logits(h), axis=-1)
        mx.async_eval(tok)
    mx.eval(tok)
    decode = time.perf_counter() - t
    peak = mx.get_peak_memory() / 2**30 if hasattr(mx, "get_peak_memory") else float("nan")
    mx.reset_peak_memory() if hasattr(mx, "reset_peak_memory") else None
    del model
    return prefill, decode, tokens, peak


def match(a: list[int], b: list[int]) -> int:
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--prompt-tokens", type=int, default=1024)
    ap.add_argument("--new-tokens", type=int, default=128)
    ap.add_argument("--skip-torch-cpu", action="store_true")
    ap.add_argument("--skip-torch-mps", action="store_true")
    a = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    prompt = build_prompt(tok, a.prompt_tokens)
    p, n = len(prompt), a.new_tokens
    rows, ref = [], None

    def report(name, prefill, decode, tokens, peak=float("nan")):
        nonlocal ref
        if ref is None:
            ref = tokens
        rows.append((name, p / prefill, n / decode, match(ref, tokens), peak))
        print(f"{name:<18} prefill {p / prefill:8.1f} tok/s   decode {n / decode:6.1f} tok/s   "
              f"greedy match {match(ref, tokens):>4}/{n}   peak {peak:.1f} GB", flush=True)

    if not a.skip_torch_cpu:
        report("torch cpu fp32", *torch_run(a.model, "cpu", prompt, n))
    if not a.skip_torch_mps:
        import torch

        if torch.backends.mps.is_available():
            report("torch mps fp32", *torch_run(a.model, "mps", prompt, n))
    for name, dtype, bits in (("mlx fp32", "float32", None), ("mlx bf16", "bfloat16", None),
                              ("mlx int8", "float32", 8), ("mlx int4", "float32", 4),
                              ("mlx bf16+int8", "bfloat16", 8), ("mlx bf16+int4", "bfloat16", 4)):
        report(name, *mlx_run(a.model, dtype, bits, prompt, n))
    print(f"\nprompt {p} tokens, {n} new tokens, reference = {rows[0][0]}")
    print("sample:", tok.decode(ref[:60]))


if __name__ == "__main__":
    main()
