# SPDX-License-Identifier: Apache-2.0
"""Opt-in exact AdaLN reuse and per-worker telemetry for MiniMax H3."""

import json
import time
from collections import Counter, OrderedDict
from pathlib import Path

import torch

attention_calls = Counter()


class ExactAdaLNCache:
    """Bounded LRU for a resident model with immutable projection weights."""

    def __init__(self, max_bytes: int):
        if max_bytes <= 0:
            raise ValueError("H3_SGLANG_ADALN_CACHE_MIB must be positive")
        self.max_bytes = max_bytes
        self.entries = OrderedDict()
        self.bytes = self.hits = self.misses = self.projections = 0

    def invalidate(self):
        self.entries.clear()
        self.bytes = 0

    def project(self, value, blocks, final_layer):
        if torch.is_grad_enabled() or torch.compiler.is_compiling():
            raise RuntimeError("Exact AdaLN caching requires eager inference")
        # Key the actual post-SiLU bytes once per model evaluation. Prompt,
        # reference layout and both schedules can change between requests.
        key = (
            value.device,
            value.dtype,
            tuple(value.shape),
            value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes(),
        )
        if key in self.entries:
            self.hits += 1
            self.entries.move_to_end(key)
            return self.entries[key][0]

        self.misses += 1
        # Use the loaded INT8 projections and their original rounding.
        params = tuple(block.adaln_proj(value) for block in blocks)
        final = final_layer.adaln_proj(value)
        self.projections += len(params) + 1
        # Each projection returns non-overlapping chunks of a single tensor.
        size = sum(
            t.numel() * t.element_size() for group in (*params, final) for t in group
        )
        result = (params, final)
        if size <= self.max_bytes:
            while self.bytes + size > self.max_bytes:
                _, (_, evicted) = self.entries.popitem(last=False)
                self.bytes -= evicted
            self.entries[key] = (result, size)
            self.bytes += size
        return result

    def stats(self):
        return {
            "entries": len(self.entries),
            "bytes": self.bytes,
            "hits": self.hits,
            "misses": self.misses,
            "original_projection_calls": self.projections,
            "budget_bytes": self.max_bytes,
        }


def audit_denoising(path, sampler, video_sigmas, audio_sigmas, calls, model):
    """Emit only schedule and cumulative execution counts, never the prompt."""
    from sglang.multimodal_gen.runtime.layers.quantization.convrot_sm80 import (
        projection_calls,
    )

    record = {
        "sampler": sampler,
        "actual_dit_calls": calls,
        "sigma_points": len(video_sigmas),
        "video_sigmas": video_sigmas,
        "audio_sigmas": audio_sigmas,
        "completed_at_unix": time.time(),
        "attention_calls_cumulative": dict(attention_calls),
        "sm80_calls_cumulative": dict(projection_calls),
        "sparse_plan": None,
        "sparse_keep": 0.0,
    }
    cache = getattr(model, "_h3_exact_adaln_cache", None)
    if cache is not None:
        record["exact_adaln_cache"] = cache.stats()
    with Path(path).open("a", encoding="utf-8") as target:
        target.write(json.dumps(record) + "\n")
