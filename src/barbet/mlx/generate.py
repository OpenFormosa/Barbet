"""Token generation for :class:`BarbetMLX`."""

from __future__ import annotations

from typing import Iterator, List, Optional, Sequence, Union

import mlx.core as mx

from .model import BarbetMLX, BarbetMLXCache


def _sample(logits: mx.array, temperature: float, top_p: float) -> mx.array:
    if temperature <= 0:
        return mx.argmax(logits, axis=-1)
    logits = logits / temperature
    if top_p < 1.0:
        probs = mx.softmax(logits, axis=-1)
        order = mx.argsort(-probs, axis=-1)
        sorted_probs = mx.take_along_axis(probs, order, axis=-1)
        keep = (mx.cumsum(sorted_probs, axis=-1) - sorted_probs) < top_p
        sorted_logits = mx.where(keep, mx.take_along_axis(logits, order, axis=-1), -mx.inf)
        choice = mx.random.categorical(sorted_logits)
        return mx.take_along_axis(order, choice[..., None], axis=-1)[..., 0]
    return mx.random.categorical(logits)


def stream_generate(
    model: BarbetMLX,
    prompt: Union[Sequence[int], mx.array, None] = None,
    *,
    inputs_embeds: Optional[mx.array] = None,
    max_new_tokens: int = 256,
    temperature: float = 0.0,
    top_p: float = 1.0,
    eos_token_id: Union[int, Sequence[int], None] = None,
    vocab_limit: Optional[int] = None,
    cache: Optional[BarbetMLXCache] = None,
    prefill_chunk_size: int = 512,
) -> Iterator[int]:
    """Yield generated token ids one at a time (batch 1).

    Give either ``prompt`` (token ids) or ``inputs_embeds`` [1, L, H] (for
    models that feed Barbet with their own embeddings, e.g. audio). Greedy by
    default. ``vocab_limit`` masks logits above that id (padding rows of the
    embedding table). Stops at ``eos_token_id`` (default: the config's).
    """
    if (prompt is None) == (inputs_embeds is None):
        raise ValueError("give exactly one of prompt / inputs_embeds")
    if inputs_embeds is None:
        ids = prompt if isinstance(prompt, mx.array) else mx.array(list(prompt))
        inputs_embeds = model.embed_tokens(ids.reshape(1, -1))
    eos = model.config.eos_token_id if eos_token_id is None else eos_token_id
    eos_set = set([eos] if isinstance(eos, int) else (eos or []))
    cache = cache or model.make_cache()

    def step_logits(hidden: mx.array) -> mx.array:
        lg = model.logits(hidden)
        if vocab_limit is not None and vocab_limit < lg.shape[-1]:
            lg = lg[..., :vocab_limit]
        return lg

    hidden = model.prefill(inputs_embeds, cache, prefill_chunk_size)
    token = _sample(step_logits(hidden), temperature, top_p)
    mx.async_eval(token)
    for _ in range(max_new_tokens):
        t = int(token.item())
        if t in eos_set:
            return
        yield t
        # Queue the next step before the caller consumes this token.
        hidden = model(model.embed_tokens(token.reshape(1, 1)), cache)[:, -1]
        token = _sample(step_logits(hidden), temperature, top_p)
        mx.async_eval(token)


def generate(model: BarbetMLX, prompt: Union[Sequence[int], mx.array, None] = None, **kwargs) -> List[int]:
    """All generated token ids (see :func:`stream_generate`)."""
    return list(stream_generate(model, prompt, **kwargs))
