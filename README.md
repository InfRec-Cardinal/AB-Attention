<p align="center">
  <a href="https://infrec-cardinal.github.io/AB-Attention/">
    <img src="https://infrec-cardinal.github.io/AB-Attention/static/images/ab-attention-logo.svg" alt="AB-Attention by Cardinal AI" width="520">
  </a>
</p>

<h3 align="center">Accurate Block Attention for Accelerating Video Diffusion Transformers</h3>

<p align="center">
  <a href="https://infrec-cardinal.github.io/AB-Attention/static/papers/ab-attention.pdf"><img src="https://img.shields.io/badge/Paper-PDF-b31b1b?style=flat-square&amp;logo=adobeacrobatreader&amp;logoColor=white" alt="Paper PDF"></a>
  <a href="https://arxiv.org/abs/2610.39663"><img src="https://img.shields.io/badge/arXiv-2610.39663-b31b1b?style=flat-square&amp;logo=arxiv&amp;logoColor=white" alt="arXiv"></a>
  <a href="https://infrec-cardinal.github.io/AB-Attention/"><img src="https://img.shields.io/badge/Project_Page-Live-2588a6?style=flat-square&amp;logo=googlechrome&amp;logoColor=white" alt="Project Page"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2ea44f?style=flat-square" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/Hardware-Hopper%20SM90-76b900?style=flat-square&amp;logo=nvidia&amp;logoColor=white" alt="NVIDIA Hopper">
</p>

<p align="center">
  <a href="#quick-start">Quick Start</a> &nbsp;·&nbsp;
  <a href="#video-level-results">Results</a> &nbsp;·&nbsp;
  <a href="#how-it-works">Method</a> &nbsp;·&nbsp;
  <a href="#repository-structure">Codebase</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

---

**AB-Attention** is a training-free sparse attention method for long-sequence video diffusion transformers. It combines intra-block query clustering (**IBCS**), without-replacement sampling with inverse inclusion-probability weighting (**SIP**), and fine-grained paged Hopper execution so that aggressive sparsity estimates dense attention rather than truncating unselected blocks.

Supports **Wan2.1-T2V (1.3B / 14B)** and **HunyuanVideo 1.0 (13B)** on NVIDIA Hopper GPUs (H20 / H100 / GH200).

<p align="center">
  <strong>89–92% attention skipped</strong> &nbsp;·&nbsp; <strong>up to 2.23× end-to-end speedup</strong> &nbsp;·&nbsp; <strong>up to +4.4 dB PSNR over baselines</strong> &nbsp;·&nbsp; <strong>training-free</strong>
</p>

## Quick Start

```bash
git clone --single-branch https://github.com/InfRec-Cardinal/AB-Attention.git
cd AB-Attention
```

<details>
<summary><strong>Installation</strong> (Linux · Python 3.10+ · PyTorch 2.6 · CUDA 12.4 · Hopper GPU)</summary>

Activate a fresh Python environment with `CUDA_HOME` pointing to the CUDA 12.4 toolkit (GCC/G++ 11 or 12):

```bash
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install ninja 'setuptools>=77' wheel
pip install --no-build-isolation -e '.[video]' --extra-index-url https://pypi.nvidia.com

# Keep the upstream SVG2 preprocessing dependency outside this checkout.
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/svg-project/Sparse-VideoGen.git ../Sparse-VideoGen
GIT_LFS_SKIP_SMUDGE=1 git -C ../Sparse-VideoGen checkout f89aedaf169ac2ae5b186bda674e53c3dc08c476
git -C ../Sparse-VideoGen submodule update --init \
  svg/kernels/3rdparty/cutlass svg/kernels/3rdparty/flashinfer
pip install -e ../Sparse-VideoGen
pip install flash-attn==2.7.4.post1 --no-build-isolation

# Build SVG2's unchanged Norm/RoPE kernels.
python - <<'PY'
from pathlib import Path
from torch.utils.cpp_extension import load

root = Path('../Sparse-VideoGen/svg/kernels').resolve()
build = root / 'build'
build.mkdir(exist_ok=True)
load('_kernels', sources=[str(root / 'csrc/ops.cu')],
     extra_include_paths=[str(root / p) for p in
                          ('include', '3rdparty/cutlass/include',
                           '3rdparty/flashinfer/include')],
     extra_cuda_cflags=['-gencode=arch=compute_90a,code=sm_90a',
                        '-U__CUDA_NO_HALF_CONVERSIONS__',
                        '-U__CUDA_NO_BFLOAT16_CONVERSIONS__',
                        '--expt-extended-lambda', '--expt-relaxed-constexpr',
                        '--use_fast_math'],
     build_directory=str(build))
PY
export PYTHONPATH="$(realpath ../Sparse-VideoGen/svg/kernels/build):${PYTHONPATH:-}"
```

> **Note:** AB-Attention uses standard `flashinfer-python==0.6.12` without any FlashInfer fork. For the standalone Q/K/V tensor API only, install `pip install --no-build-isolation -e .` (no video dependencies or SVG2 needed).

</details>

### 1. Generate a video

```bash
python generate.py --model wan1.3b \
  --prompt "A penguin walks across a snowy beach." \
  --output outputs/wan.mp4
```

Use `--model wan14b` or `--model hunyuan` for the 13B/14B models, `--dense` for the matched FlashAttention-3 baseline, `--cube-layout` for optional 4×4×4 spatiotemporal grouping, and `--warmup` to report warmed end-to-end timing.

### 2. Standalone Q/K/V attention API

Works directly with BF16 tensors shaped `[B, H, N, 128]` (`N` divisible by 4) on Hopper GPUs:

```python
from ab_attention import apply_plan, build_plan

plan = build_plan(q, k, sample_pages=64)
output = apply_plan(q, k, v, plan)
```

<details>
<summary><strong>Paper evaluation settings, existing Diffusers pipelines, and optional cube layout</strong></summary>

| Setting | Wan2.1 (1.3B / 14B) | HunyuanVideo 1.0 (13B) |
| --- | --- | --- |
| Resolution | 1280 × 720 | 1280 × 720 |
| Frames / steps | 81 / 50 | 129 / 50 |
| Scheduler | UniPC, flow shift 5 | FlowMatch Euler, shift 7 |
| Guidance | CFG 5 | Embedded guidance 6, true CFG 1 |
| Sample pages / keys | 64 / 8,192 | 71 / 9,088 |
| Text sequence length | 512 | 256 |

Both models run in BF16 with dense FA3 for steps 1–10 and layer 0 at every step, refreshing sampling plans on steps 11, 15, …, 47 and storing plans in pinned host memory between calls. Wan shares one plan across conditional/unconditional CFG passes; Hunyuan keeps video↔text interactions exact.

- **Local checkpoints & reproducibility:** pass `--model-path /path/to/model`, `--latents noise.npy` (float32), and `--negative-prompt`.
- **Quick smoke test:** `--height 256 --width 256 --frames 17 --steps 15 --sample-pages 1`.

#### Integrate into an existing Diffusers pipeline

```python
from ab_attention.video import install_wan

schedule = install_wan(pipe)
schedule.reset()  # Fresh per-layer plans for each video.
video = pipe(
    prompt=prompt,
    num_inference_steps=50,
    callback_on_step_end=schedule.step_end,
).frames[0]
```

For HunyuanVideo, call `install_hunyuan(pipe, height=720, width=1280, num_frames=129)` and `schedule.set_prompt(prompt)` before each generation with `max_sequence_length=256` and `true_cfg_scale=1`.

#### Optional 4×4×4 cube layout

Pass `--cube-layout` (or call `use_cube_layout(pipe, schedule, height=..., width=..., num_frames=...)` after installation) to reorder video tokens and RoPE positions into 4×4×4 spatiotemporal cubes from step 11 onward, restoring raster order before unpatchifying. Paper numbers below use the original raster order.

</details>

## Video-Level Results

End-to-end evaluation on the 600-prompt **Penguin Benchmark** (quality vs. matched dense references; speed vs. matched dense FlashAttention-3 on NVIDIA H20):

| Model | Attention Skipped ↑ | PSNR ↑ | SSIM ↑ | LPIPS ↓ | End-to-End Speedup ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Wan2.1-T2V · 1.3B | 89.16% | 34.436 | 0.9328 | 0.0734 | **2.01×** |
| Wan2.1-T2V · 14B | 89.16% | 30.788 | 0.9169 | 0.0964 | **1.84×** |
| HunyuanVideo · 13B | 92.35% | 34.347 | 0.9480 | 0.0700 | **2.23×** |

### Side-by-side comparison (same prompt & seed)

<table>
  <tr>
    <th align="center">Dense Attention (Reference)</th>
    <th align="center">AB-Attention (Ours)</th>
  </tr>
  <tr>
    <td align="center">
      <video src="https://github.com/user-attachments/assets/ceb7c049-2812-43d0-868b-c739f5ff982b" poster="https://infrec-cardinal.github.io/AB-Attention/static/images/magpie-dense.webp" controls muted loop playsinline preload="metadata" width="100%" aria-label="Magpie generated with dense attention"></video>
    </td>
    <td align="center">
      <video src="https://github.com/user-attachments/assets/775f227d-857f-4425-9b79-f9c6435419e6" poster="https://infrec-cardinal.github.io/AB-Attention/static/images/magpie-ab-attention.webp" controls muted loop playsinline preload="metadata" width="100%" aria-label="Magpie generated with AB-Attention"></video>
    </td>
  </tr>
</table>

Visit the [project page](https://infrec-cardinal.github.io/AB-Attention/) for interactive 4-way comparisons against Dense, DFSAttn, and SVG2.

## How It Works

<p align="center">
  <img src="https://infrec-cardinal.github.io/AB-Attention/static/images/overview.png" alt="AB-Attention overview: IBCS scoring, SIP sampling with inverse inclusion-probability weighting, and fine-grained paged execution" width="100%">
</p>

1. **Intra-Block Clustering Selector (IBCS)** clusters queries locally within each 128-token block to score fine 4-token key/value blocks without permuting token order.
2. **Sampling with Inclusion-Probability Weighting (SIP)** draws key/value blocks without replacement in proportion to their importance and applies $\log_2(1/\pi)$ logit shifts to estimate dense attention unbiasedly.
3. **Fine-Grained Paged Execution** gathers selected 4-token blocks into full Hopper tensor-core tiles through FlashInfer's FA3 paged backend.

## Repository Structure

| Path | Responsibility |
| --- | --- |
| [`generate.py`](generate.py) | CLI entrypoint to load Wan2.1 / HunyuanVideo, install AB-Attention, and export MP4 |
| [`ab_attention/video.py`](ab_attention/video.py) | Denoising schedule, pinned plan reuse, cube layout hook, and Diffusers integration |
| [`ab_attention/attention.py`](ab_attention/attention.py) | Public `SamplePlan`, `build_plan`, `apply_plan`, and `ab_attention` API |
| [`ab_attention/flashinfer_backend.py`](ab_attention/flashinfer_backend.py) | Hopper FlashInfer FA3 paged-attention adapter with SIP logit shifts |
| [`csrc/ibcs.cu`](csrc/ibcs.cu) & [`csrc/sip.cu`](csrc/sip.cu) | CUDA kernels for intra-block clustering scoring and bucket-prefix SIP sampling |

## Citation

```bibtex
@misc{xu2026abattention,
  title = {{AB-Attention}: Accurate Block Attention for Accelerating Video Diffusion Transformers},
  author = {Bin Xu and Mo Zhang and Zhengfeiyang Zhang and Xinfeng Yang and
            Yixing Ma and Wei Wang and HeXin Wang and Pengfei Zhou and Wangbo Zhao},
  year = {2026},
  eprint = {2610.39663},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2610.39663}
}
```

## License

Released under the [MIT License](LICENSE). Vendored FlashInfer device helpers in [`csrc/flashinfer/`](csrc/flashinfer/) remain under the Apache-2.0 license ([`csrc/flashinfer/LICENSE`](csrc/flashinfer/LICENSE)).
