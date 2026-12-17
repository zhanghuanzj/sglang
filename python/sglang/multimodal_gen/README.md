<div align="center"  style="display:block; margin:auto;">
<img src=https://github.com/lm-sys/lm-sys.github.io/releases/download/test/sgl-diffusion-logo.png width="80%"/>
</div>

**SGLang diffusion is an inference framework for accelerated image/video generation.**

SGLang diffusion features an end-to-end unified pipeline for accelerating diffusion models. It is designed to be modular and extensible, allowing users to easily add new models and optimizations.

## Key Features

SGLang Diffusion has the following features:
  - Broad model support: Wan, FastWan, FLUX, Qwen-Image / Qwen-Image 2.1 / Qwen-Image 2.1 Turbo, LongCat-Image, Z-Image, Anima, Ideogram 4, Krea-2, Cosmos3, LTX-2/LTX-2.3/LTX-2.5, MiniMax-H3, FastH3, VDN-H3, LingBot Video MoE, LingBot World, SANA-Video/SANA-WM, JoyEcho, MOVA, GLM-Image, ERNIE-Image, Hunyuan3D, and more
  - Fast inference speed: empowered by optimized `sgl-kernel` kernels, scheduler/runtime improvements, caching acceleration, and native diffusion hot-path optimizations
  - Ease of use: OpenAI-compatible api, CLI, python sdk, and a [ComfyUI plugin](apps/ComfyUI_SGLDiffusion/README.md)
  - [Conditioning reuse](https://docs.sglang.io/docs/sglang-diffusion/caching-acceleration#conditioning-cache): bounded CPU caching for repeated text/image inputs and VAE posteriors, with `--disable-conditioning-cache` to opt out
  - Multi-platform support:
    - NVIDIA GPUs (H100, H200, A100, B200, 4090, 5090)
    - AMD GPUs (MI300X, MI325X, MI355X)
    - Intel XPUs
    - Ascend NPU (A2, A3)
    - Apple Silicon (M-series via MPS)
    - Moore Threads GPUs (MTT S5000)

### AMD/ROCm Support

SGLang Diffusion supports AMD Instinct GPUs through ROCm. On AMD platforms, we use the Triton attention backend and leverage AITER kernels for optimized layernorm and other operations. See the [installation guide](https://docs.sglang.io/docs/sglang-diffusion/installation) for setup instructions.

### Moore Threads/MUSA Support

SGLang Diffusion supports Moore Threads GPUs (MTGPU) through the MUSA software stack. On MUSA platforms, we use FlashAttention (FA3) when available; also supports Sage Attention when installed; otherwise falls back to the Torch SDPA backend. See the [installation guide](https://docs.sglang.io/docs/sglang-diffusion/installation) for setup instructions.

### Apple MPS Support

SGLang Diffusion supports Apple Silicon (M-series) via the MPS backend. Since Triton is Linux-only, Triton kernels are replaced with PyTorch-native fallbacks on MPS. See the [installation guide](https://docs.sglang.io/docs/sglang-diffusion/installation) for setup instructions.

## Getting Started

Docker is recommended for Linux GPU deployments. Follow the [installation guide](https://docs.sglang.io/docs/sglang-diffusion/installation) to start a container with diffusion dependencies included, or choose pip/uv, source installation, or another platform's setup. Run the examples below inside that environment.

Video output requires a system `ffmpeg` with the `libx264` encoder on `PATH`. For Ubuntu source or pip installations, install it with `sudo apt-get install ffmpeg`; on macOS, use `brew install ffmpeg`.


## Inference

Here's a minimal example to generate a video using the default settings:

```python
from sglang.multimodal_gen import DiffGenerator

def main():
    # Create a diff generator from a pre-trained model
    generator = DiffGenerator.from_pretrained(
        model_path="Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        num_gpus=1,  # Adjust based on your hardware
    )

    # Generate the video
    video = generator.generate(
        sampling_params_kwargs=dict(
            prompt="A curious raccoon peers through a vibrant field of yellow sunflowers, its eyes wide with interest.",
            return_frames=True,  # Also return frames from this call (defaults to False)
            output_path="my_videos/",  # Controls where videos are saved
            save_output=True
        )
    )

if __name__ == '__main__':
    main()
```

Or, more simply, with the CLI:

```bash
sglang generate --model-path Wan-AI/Wan2.1-T2V-1.3B-Diffusers \
    --component-residency text_encoder=component-offload --pin-cpu-memory \
    --prompt "A curious raccoon" \
    --save-output
```

### Component residency

Use `--component-residency COMPONENT=MODE` to choose one runtime mode for each
loaded component:

- `resident` keeps the complete component on the accelerator.
- `component-offload` stores the complete component on CPU between uses.
- `snapshot-offload` keeps a CPU weight snapshot while the complete component
  runs on the accelerator, avoiding a weight copy back to CPU after each use.
- `layerwise-offload` streams the component's declared layers from CPU.

`COMPONENT` can be an exact `model_index.json` key or one of `all`, `dit`,
`text_encoder`, `image_encoder`, and `vae`. Exact keys override groups, and
groups override `all`. Existing options such as `--dit-cpu-offload`,
`--text-encoder-cpu-offload`, `--image-encoder-cpu-offload`,
`--vae-cpu-offload`, and `--cpu-offload-components` remain supported. See the
[CLI reference](https://docs.sglang.io/docs/sglang-diffusion/api/cli#component-residency)
for precedence and compatibility details.

### LoRA support

Apply LoRA adapters via `--lora-path`:

```bash
sglang generate \
  --model-path Qwen/Qwen-Image-Edit-2511 \
  --lora-path prithivMLmods/Qwen-Image-Edit-2511-Anime \
  --prompt "Transform into anime." \
  --image-path "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/diffusers/cat.png" \
  --save-output
```

For more usage examples (e.g. OpenAI compatible API, server mode), check the [CLI reference](https://docs.sglang.io/docs/sglang-diffusion/api/cli).

### MiniMax H3 on A100 (SM80)

To build a separately named distribution from the current Git commit, run
the following from the repository root with Python 3.12 and `build` installed.

```bash
python scripts/release/build_h3_sm80_wheel.py 0.5.23+vg.a100.20261217
```

The resulting `sglang-vg-a100` wheel omits optional Rust extensions and
provides the same `sglang` import and command. Install it in a separate
environment from upstream SGLang. Use `sglang-vg-a100[diffusion,h3-sm80]`
when installing from a package index.

The optional single-GPU profile targets MiniMax H3 Ref2VA with serialized
ConvRot INT8 weights, grouped QKV layout, dense PyTorch SDPA, and 20 steps.
Set these before creating the worker. Without these flags, H3 keeps the
upstream Euler sampler and the standard projection backend.

```bash
export H3_SGLANG_SM80=1
export H3_SGLANG_SAMPLER=res_multistep
export H3_SGLANG_ADALN_CACHE=1
export H3_SGLANG_ADALN_CACHE_MIB=1536
# Optional JSONL counters, one path per worker
export H3_SGLANG_AUDIT="$PWD/denoising.jsonl"
```

Install the `diffusion` and `h3-sm80` extras. The first eligible projection
builds a CUDA library with nvcc and a C++20 host compiler. Set
`SGLANG_CACHE_DIR` to a writable directory for reuse across restarts.
The tested stack uses Python 3.12, PyTorch 2.14.1 with CUDA 13.0 and
comfy-kitchen 0.2.43. The wheel includes the kernel source.

- Use one resident DiT in eager mode with `minimax_h3_adaln_online=False`,
  layerwise offload disabled, and fixed weights. The bounded AdaLN cache
  keys the exact embedding bytes and invalidates on a model weight refresh.
- The optimized path fuses ConvRot and row quantization for contiguous BF16
  inputs with at least 4,096 rows, group size 256 and no bias. Only the
  7168 → 5376 and 14336 → 5376 projections use it. Other layouts use the
  existing backend.
- Set `num_inference_steps=20`, `flow_shift=12.0`, `audio_flow_shift=3.0`
  and `reference_resize_mode="match"` on the generation request. The
  sampler maintains separate video and audio history for each request.
- For the 50-block model, expect 1,000 calls to each projection per
  20-step video. Subtract successive `sm80_calls_cumulative` records when
  reusing the same worker. Use `H3_SGLANG_SAMPLER=euler` for rollouts.

Run `pytest python/sglang/multimodal_gen/test/unit/test_minimax_h3_sm80.py`
to check the sampler, cache and projection fallback. The two CUDA parity
tests require an SM80 GPU and the optional dependencies above.

## Contributing

All contributions are welcome. The contribution guide is available [here](https://docs.sglang.io/docs/sglang-diffusion/contributing).

## Acknowledgement

We learnt and reused code from the following projects:

- [FastVideo](https://github.com/hao-ai-lab/FastVideo.git). The major components of this repo are based on a fork of FastVideo on Sept. 24, 2025.
- [xDiT](https://github.com/xdit-project/xDiT). We used the parallelism library from it.
- [diffusers](https://github.com/huggingface/diffusers) We used the pipeline design from it.
