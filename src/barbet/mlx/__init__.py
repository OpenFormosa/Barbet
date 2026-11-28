"""Barbet inference on Apple Silicon with MLX (optional: ``pip install -e ".[mlx]"``).

    from barbet.mlx import BarbetMLX, generate
    model = BarbetMLX.from_pretrained("path/or/repo", quantize=8)
    ids = generate(model, prompt_ids, max_new_tokens=64)

The MLX path does not use torch or transformers: config and weights are read
straight from ``config.json`` and ``*.safetensors``. The core ``barbet``
package never imports this subpackage.
"""

from .generate import generate, stream_generate
from .model import BarbetMLX, BarbetMLXCache, BarbetMLXConfig, QuantizedWeight, ssd_scan

__all__ = [
    "BarbetMLX",
    "BarbetMLXCache",
    "BarbetMLXConfig",
    "QuantizedWeight",
    "generate",
    "stream_generate",
    "ssd_scan",
]
