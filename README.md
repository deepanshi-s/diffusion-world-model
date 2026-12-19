# diffusion-world-model

A class-conditional **Diffusion Transformer (DiT)** trained from scratch on CIFAR-10 with a **DDPM** objective, plus a **DDIM** sampler. The DDIM sampler produces samples comparable to 1000-step DDPM using 50 steps (20× fewer network calls) from the same checkpoint.

This repo is the image-diffusion base for later work on video and world models.


### Sample progression on training steps with DDPM
| step 2500 | step 5000 | step 10000 |
|---|---|---|
| ![step 2500](samples/samples_step0002500.png) | ![step 5000](samples/samples_step0005000.png) | ![step 10000](samples/samples_step0010000.png) |

| step 40000 | step 60000 | step 97500 |
|---|---|---|
| ![step 40000](samples/samples_step0040000.png) | ![step 60000](samples/samples_step0060000.png) | ![step 97500](samples/samples_step0097500.png) |



## Sample generation with DDPM vs DDIM

| | DDIM | DDPM |
|---|---|---|
| **Steps** | 50 | 1000 |
| **Time (80 samples)** | **0.84 s** | 16.5 s |

**DDIM is 19.7× faster**, matching its 20× fewer network calls.

| DDIM, 50 steps | DDPM, 1000 steps |
|---|---|
| ![DDIM samples](ddim_sample_gen.png) | ![DDPM samples](ddpm_sample_gen.png) |

*Same EMA checkpoint and the same starting noise `x_T`. One CIFAR-10 class per column (airplane → truck), 8 samples each.*

## What's implemented

**Model: DiT with adaLN-Zero** (`dit.py`, ~21.9M params)
- Patchify (4×4 patches → 64 tokens), linear patch embedding, learned positional embeddings
- Conditioning = label embedding + timestep embedding (sinusoidal → 2-layer MLP). The label table has `num_classes + 1` entries, reserving a null class for classifier-free guidance.
- 8 DiT blocks, each with:
  - adaLN-Zero: `SiLU → Linear(d, 6d)` producing shift, scale and gate for attention and MLP, zero-initialized, so every block starts as the identity
  - LayerNorm without affine parameters, modulated as `(1 + γ)·LN(x) + β`
  - fused-QKV multi-head attention (`F.scaled_dot_product_attention`)
- Conditioned final layer (adaptive LN), then a zero-initialized output projection, then unpatchify back to `(B, C, H, W)`
- Predicts the noise ε (fixed variance)

**Diffusion** (`sampler.py`)
- **Cosine noise schedule** (Nichol & Dhariwal): ᾱ defined from the cosine, β clipped at 0.999, ᾱ recomputed as a cumulative product
- **DDPM**: forward noising `q(x_t | x_0)` for training, and the ancestral sampling step with posterior variance β̃_t
- **DDIM**: jumps `t → t − stride` using only ᾱ, with σ controlled by η (η = 0 deterministic, η = 1 DDPM-like). x̂₀ is clamped to [−1, 1] before re-noising.

**Training** (`train.py`)
- L_simple: MSE between the true noise ε and the predicted noise ε_θ, with t sampled uniformly from 1…1000
- AdamW, lr 1e-4, no weight decay; fp16 autocast + GradScaler
- Gradient accumulation: batch 64 × 4 micro-batches = 256 per optimizer step
- EMA of the weights (decay 0.999); samples are always drawn from the EMA model
- Data scaled to [−1, 1], random horizontal flip
- Logged to W&B: train/val loss, plus sample grids at every checkpoint

## Usage

```bash
# train (all hyperparameters are in configs.yaml)
python train.py --wandb_id <run-id> --model_save_path trained_models/diffusion_ddpm.pt

# DDPM vs DDIM sample grids from a checkpoint, same x_T for both
python sample_generation.py --load_from_ckpt trained_models/diffusion_ddpm.pt
# → samples/ddpm/  and  samples/ddim/
```

The DDIM settings live in `configs.yaml`: `stride` (20 → 50 steps) and `eta`.

## Notes and lessons

- **x̂₀ clamping is needed for DDIM with the cosine schedule.** ᾱ_T is close to 0, so x̂₀ = (x_t − √(1−ᾱ_t)·ε_θ)/√ᾱ_t amplifies small errors in ε_θ enormously on the first jumps. Without the clamp, samples saturate. Neither paper mentions this clamp; the official code uses it (`clip_denoised` / `clip_sample`).
- **No retraining for DDIM:** DDIM keeps the same marginals q(x_t | x_0), so the DDPM-trained ε_θ is used unchanged.

## Files

| File | Purpose |
|---|---|
| `dit.py` | DiT model |
| `sampler.py` | cosine schedule, DDPM and DDIM |
| `train.py` | training loop, EMA, checkpoints, periodic sample grids |
| `sample_generation.py` | DDPM vs DDIM grids from a checkpoint |
| `dataloader.py` | CIFAR-10 loaders, scaled to [−1, 1] |
| `configs.yaml` | all hyperparameters |

## References

- Ho, Jain, Abbeel. *Denoising Diffusion Probabilistic Models* (2020)
- Song, Meng, Ermon. *Denoising Diffusion Implicit Models* (2020)
- Nichol, Dhariwal. *Improved Denoising Diffusion Probabilistic Models* (2021): cosine schedule
- Peebles, Xie. *Scalable Diffusion Models with Transformers* (2023): DiT, adaLN-Zero
- Lilian Weng. *What are Diffusion Models?* (2021)
