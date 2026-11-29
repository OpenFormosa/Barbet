"""Parity of the MLX inference path against the PyTorch reference (Apple Silicon only)."""

from __future__ import annotations

import os

# MLX uses TF32 for float32 matmuls on recent Apple GPUs by default (~1e-3
# relative error); parity tests need full float32.
os.environ.setdefault("MLX_ENABLE_TF32", "0")

import numpy as np
import pytest
import torch

mx = pytest.importorskip("mlx.core")

from barbet import BarbetConfig, BarbetForCausalLM  # noqa: E402
from barbet.mlx import BarbetMLX, generate, ssd_scan  # noqa: E402

ATOL = 2e-4


def tiny_config(**overrides) -> BarbetConfig:
    kw = dict(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
        sliding_window_size=16,
        global_attention_layers=[0],
        mamba_layers=[2],
        mamba_d_state=8,
        initializer_range=0.15,
        tie_word_embeddings=True,
        pad_token_id=3,
        bos_token_id=1,
        eos_token_id=2,
        unk_token_id=0,
    )
    kw.update(overrides)
    return BarbetConfig(**kw)


def build(tmp_path, **overrides):
    torch.manual_seed(0)
    model = BarbetForCausalLM(tiny_config(**overrides)).eval()
    with torch.no_grad():  # non-trivial values for parameters that start at constants
        for name, p in model.named_parameters():
            if name.endswith(("A_log", "dt_bias", "D", "sink_logits")) or "norm" in name:
                p.copy_(torch.randn_like(p) * 0.3 + (1.0 if "norm" in name or name.endswith(".D") else 0.0))
    model.save_pretrained(tmp_path)
    return model, BarbetMLX.from_pretrained(str(tmp_path))


def torch_logits(model, ids):
    with torch.no_grad():
        return model(input_ids=torch.tensor([ids])).logits[0].float().numpy()


def mlx_logits(model, ids, cache=None):
    h = model(model.embed_tokens(mx.array([ids])), cache)
    return np.array(model.logits(h)[0])


VARIANTS = {
    "default": {},
    "clip_sink": {"qk_logit_clip": True, "qk_clip_threshold": 2.0, "attention_sink": True},
    "untied_linear_rope": {"tie_word_embeddings": False, "rope_scaling": {"type": "linear", "factor": 2.0}},
}


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_full_forward_matches_torch(tmp_path, variant):
    ref, model = build(tmp_path, **VARIANTS[variant])
    ids = np.random.default_rng(1).integers(4, 128, 40).tolist()  # longer than the sliding window
    np.testing.assert_allclose(mlx_logits(model, ids), torch_logits(ref, ids), atol=ATOL, rtol=1e-3)


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_cached_decode_matches_full_forward(tmp_path, variant):
    _, model = build(tmp_path, **VARIANTS[variant])
    ids = np.random.default_rng(2).integers(4, 128, 48).tolist()
    full = mlx_logits(model, ids)
    cache = model.make_cache()
    rows = [mlx_logits(model, ids[:7], cache)]  # prompt
    rows += [mlx_logits(model, ids[7:20], cache)]  # a second prompt chunk
    rows += [mlx_logits(model, [t], cache) for t in ids[20:]]  # one token at a time
    np.testing.assert_allclose(np.concatenate(rows), full, atol=ATOL, rtol=1e-3)


def test_greedy_generation_matches_torch(tmp_path):
    ref, model = build(tmp_path)
    prompt = np.random.default_rng(3).integers(4, 128, 12).tolist()
    with torch.no_grad():
        out = ref.generate(torch.tensor([prompt]), max_new_tokens=40, do_sample=False, eos_token_id=None,
                           pad_token_id=3, min_new_tokens=40)
    expected = out[0, len(prompt):].tolist()
    got = generate(model, prompt, max_new_tokens=40, eos_token_id=[])
    assert got == expected


def test_ssd_scan_matches_recurrence():
    rng = np.random.default_rng(4)
    b, l, h, p, n = 2, 70, 4, 8, 6  # length not a multiple of the chunk
    x = mx.array(rng.standard_normal((b, l, h, p)).astype(np.float32))
    dt = mx.array(np.log1p(np.exp(rng.standard_normal((b, l, h)))).astype(np.float32))
    a = mx.array(-np.exp(rng.standard_normal(h) * 0.5).astype(np.float32))
    bb = mx.array(rng.standard_normal((b, l, h, n)).astype(np.float32))
    cc = mx.array(rng.standard_normal((b, l, h, n)).astype(np.float32))
    s0 = mx.array(rng.standard_normal((b, h, p, n)).astype(np.float32))
    state, ys = s0, []
    for t in range(l):
        state = state * mx.exp(dt[:, t] * a)[:, :, None, None] + (dt[:, t, :, None, None] * x[:, t, :, :, None]) * bb[:, t, :, None, :]
        ys.append(mx.sum(state * cc[:, t, :, None, :], axis=-1))
    y_ref = mx.stack(ys, axis=1)
    y, final = ssd_scan(x, dt, a, bb, cc, s0, chunk=16)
    np.testing.assert_allclose(np.array(y), np.array(y_ref), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(np.array(final), np.array(state), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("bits,min_corr", [(8, 0.999), (4, 0.85)])  # tiny random weights; real-model quality: scripts/bench_mlx.py
def test_quantized_logits_stay_close(tmp_path, bits, min_corr):
    _, model = build(tmp_path)
    ids = np.random.default_rng(5).integers(4, 128, 24).tolist()
    ref = mlx_logits(model, ids)
    q = BarbetMLX.from_pretrained(str(tmp_path), quantize=bits, group_size=32)
    got = mlx_logits(q, ids)
    assert np.corrcoef(ref.ravel(), got.ravel())[0, 1] > min_corr
