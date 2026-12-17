# SPDX-License-Identifier: Apache-2.0
"""Tests for the opt-in, single-GPU MiniMax H3 inference path."""

import json
import math
from types import SimpleNamespace

import pytest
import torch
from sglang.multimodal_gen.runtime.layers.quantization import convrot_sm80
from sglang.multimodal_gen.runtime.layers.quantization.convrot_int8_comfy_kitchen import (
    ConvRotInt8ComfyKitchenLinearMethod,
)
from sglang.multimodal_gen.runtime.models.dits.minimax_h3_int8 import ExactAdaLNCache
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.denoise_loop import (
    minimax_h3_denoise_loop,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.res_multistep import (
    ResMultistepUpdate,
)
from sglang.multimodal_gen.test.unit.test_minimax_h3_denoise_loop import _branch


def test_res_multistep_three_steps():
    # The middle step has h=log(2), c2=-1, x0=2 and previous x0=1.
    state = torch.zeros(1)
    update = ResMultistepUpdate([1.0, 0.5, 0.25, 0.0], torch.device("cpu"))
    update(state, torch.tensor([1.0]), torch.tensor(1.0), 0)
    assert state.item() == 0.5
    update(state, torch.tensor([3.0]), torch.tensor(0.5), 1)

    expected = 0.25 + 1.0 + 1.0 - 0.5 / math.log(2)
    assert state.item() == pytest.approx(expected)
    update(state, torch.tensor([-2.0]), torch.tensor(0.25), 2)
    assert state.item() == pytest.approx(expected - 0.5)


def test_res_multistep_preserves_reference_rows_and_records_calls(
    monkeypatch, tmp_path
):
    branch = _branch("ref2va")
    video = torch.zeros(branch.img_pos.numel(), 96)
    audio = torch.zeros(branch.audio_pos.numel(), 32)
    video_ref = torch.ones(branch.video_target_start, 96)
    audio_ref = torch.full((branch.audio_target_start, 32), 3.0)
    audit = tmp_path / "denoise.jsonl"
    monkeypatch.setenv("H3_SGLANG_SAMPLER", "res_multistep")
    monkeypatch.setenv("H3_SGLANG_AUDIT", str(audit))

    def predict(model, kwargs, step):
        return torch.full_like(
            video[branch.video_target_slice], 1.0 + step
        ), torch.ones_like(audio)

    args = {
        "model": SimpleNamespace(prepare_adaln_plans=lambda _: None),
        "model_forward": predict,
        "positive": branch,
        "initial_video_rows": video,
        "initial_audio_rows": audio,
        "keyframe_cond_rows": video_ref,
        "audio_ref_rows": audio_ref,
        "sigmas_video": [1.0, 0.5, 0.25, 0.0],
        "sigmas_audio": [1.0, 0.8, 0.1, 0.0],
        "device": torch.device("cpu"),
    }
    v, a = minimax_h3_denoise_loop(**args)
    assert torch.equal(v[branch.cond_row_idx], video_ref)
    assert torch.equal(a[branch.audio_ref_row_idx], audio_ref)
    torch.testing.assert_close(
        a[branch.audio_target_slice], torch.ones_like(a[branch.audio_target_slice])
    )
    assert not torch.equal(
        v[branch.video_target_slice], torch.zeros_like(v[branch.video_target_slice])
    )
    again = minimax_h3_denoise_loop(**args)
    assert torch.equal(again[0], v) and torch.equal(again[1], a)
    records = [json.loads(line) for line in audit.read_text().splitlines()]
    assert len(records) == 2
    for record in records:
        assert record["sampler"] == "res_multistep"
        assert record["sigma_points"] == 4
        assert record["actual_dit_calls"] == 3

    monkeypatch.setenv("H3_SGLANG_SAMPLER", "invalid")
    with pytest.raises(ValueError, match="H3_SGLANG_SAMPLER"):
        minimax_h3_denoise_loop(**args)


@torch.inference_mode()
def test_adaln_hits_eviction_and_invalidation():
    layer = SimpleNamespace(adaln_proj=lambda x: (x * 3).chunk(2, dim=-1))
    cache = ExactAdaLNCache(max_bytes=64)
    a = torch.ones((2, 4))
    first = cache.project(a, [layer], layer)
    assert first is cache.project(a.clone(), [layer], layer)
    assert cache.stats()["hits"] == 1
    assert cache.stats()["original_projection_calls"] == 2
    a.zero_()
    assert cache.project(a, [layer], layer) is not first
    assert cache.stats()["entries"] == 1
    assert cache.stats()["bytes"] == 64
    cache.invalidate()
    assert cache.stats()["bytes"] == 0
    tiny = ExactAdaLNCache(max_bytes=1)
    tiny.project(a, [layer], layer)
    assert tiny.stats()["entries"] == 0


def test_unsupported_projection_falls_back():
    x = torch.zeros((1, 7168), dtype=torch.bfloat16)
    assert convrot_sm80.try_linear(x, x, x, None, 256) is None


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 0),
    reason="requires SM80",
)
@pytest.mark.parametrize("width", [7168, 14336])
@torch.inference_mode()
def test_sm80_projection_matches_comfy_kitchen(width, monkeypatch):
    pytest.importorskip("comfy_kitchen")
    generator = torch.Generator(device="cuda").manual_seed(7)
    x = torch.randn(
        (2, 2048, width), dtype=torch.bfloat16, device="cuda", generator=generator
    )
    x[0, 0].zero_()
    x[0, 1].fill_(1)
    x[0, 2] *= 8192
    layer = SimpleNamespace(
        weight=torch.randint(
            -127,
            128,
            (5376, width),
            dtype=torch.int8,
            device="cuda",
            generator=generator,
        ),
        weight_scale=torch.rand(5376, 1, device="cuda", generator=generator) / 128,
    )
    method = ConvRotInt8ComfyKitchenLinearMethod(
        None, group_size=256, is_checkpoint_serialized=True
    )
    key = f"convrot_{width}_5376"
    start = convrot_sm80.projection_calls[key]
    monkeypatch.delenv("H3_SGLANG_SM80", raising=False)
    original = method.apply(layer, x)
    assert convrot_sm80.projection_calls[key] == start
    monkeypatch.setenv("H3_SGLANG_SM80", "1")
    actual = method.apply(layer, x)
    assert convrot_sm80.projection_calls[key] == start + 1
    assert torch.equal(actual, original)
