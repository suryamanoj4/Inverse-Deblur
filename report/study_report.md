---
title: "Classical-ML vs. Modern Deblurring under One Protocol"
subtitle: "A Complete Study Report: M1 vs. M2, with Texture, Stability and Perceptual Analyses"
authors:
  - Surya Manoj Pentakota (2026701036)
  - Kevin Paul Reddy Janagari (2026900006)
affiliation: IIIT Hyderabad
date: 2026-11-12
updated: 2026-11-28
status: final (Phase 1 report)
tags:
  - deblurring
  - report
  - M1
  - M2
  - H2
  - H3
  - LPIPS
---

# Classical-ML vs. Modern Deblurring under One Protocol

### A Complete Study Report: M1 vs. M2, with Texture, Stability and Perceptual Analyses

**Surya Manoj Pentakota (2026701036)** · **Kevin Paul Reddy Janagari (2026900006)** · IIIT Hyderabad

*Phase 1 report — November 12, 2026 · results under protocol v1 (mid-evaluation); status updated November 28, 2026*

> **This is the Phase 1 report (M1 vs. M2, protocol v1).** The project is complete. Phase 2 (M3, protocol v2, real blur) and Phase 3 (where the kernel enters a network) are summarised in §11 and §12; the final results are in [`report/final_report.pdf`](final_report.pdf) and the final deck [`report/final_presentation.pptx`](final_presentation.pptx). The Phase 1 tables below are unchanged.

## Abstract

We compare a data-only deep network (M1, NAFNet) against physics-aware classical-ML solvers that know the blur kernel and noise level (M2, led by ADMM with an EPLL Gaussian-mixture prior) on BSDS500 under a single locked protocol: the same images, kernels, noise levels and seeded observations for every method. On the training kernels the two arms are close: NAFNet leads by 0.2–0.5 dB for σ ≥ 5/255, while EPLL leads by 0.9 dB at σ = 1/255. Under kernel mismatch the picture changes. On unseen motion and Gaussian parameters NAFNet loses 2.9 dB on average and EPLL 0.35 dB, and EPLL wins every noise level, by up to 6.4 dB. A per-noise-level ablation shows that knowing σ is worth at most 0.25 dB to NAFNet, so its deficit comes from not knowing the kernel. We also show that the noiseless (σ = 0) condition is an inverse crime that inflates physics-aware results to 80–100 dB, which disappears once observations are quantized to 8 bits. Three further experiments refine the picture. Under a transfer attack (a perturbation optimised against NAFNet), ADMM-EPLL loses 2–17 times less PSNR than NAFNet at σ ≥ 5/255; at σ = 1/255 it remains more stable in distribution (92% of cells) but not under kernel mismatch (38–41%), where its almost unregularised λ amplifies the perturbation. Perceptually (LPIPS), M1 is clearly better in distribution even where PSNR is tied, while under mismatch the physics-aware TV solver is perceptually best at almost every noise level. Contrary to our hypothesis H2, the deep network's in-distribution advantage comes from smooth images, not textured ones. The unrolled arm (M3) was trained in Phase 2 and is not part of this Phase 1 report; its results are in the final report.

## Executive summary

This report asks one question: **when a deblurring method is built around the physics of the blur operator, does that actually help compared with a network that learns the inverse purely from data?**

We answer with a controlled comparison on BSDS500 under one degradation protocol. The core comparison is **M1** (data-only deep networks: NAFNet and U-Net) against **M2** (physics-aware classical-ML solvers: Wiener, Richardson–Lucy, FISTA-TV and ADMM-EPLL). A third arm, **M3** (physics-aware unrolled networks: USRNet, ISTA-Net, LISTA), was trained in Phase 2, after this comparison, so it is not part of the results below (summary in §11).

| Question | Short answer |
|---|---|
| **In distribution ($P_1$), is the deep network better?** | Essentially tied in PSNR: 27.48 vs. 27.43 dB on average over σ>0. NAFNet wins at σ≥5 by 0.2–0.5 dB; EPLL wins at σ=1 by 0.9 dB. NAFNet is clearly better perceptually (LPIPS). |
| **Does the deep network survive an unseen kernel?** | Not on motion. On $P_2$-interp NAFNet loses 2.9 dB of its gain over the blurred input; EPLL loses 0.35 dB. EPLL wins every $P_2$ cell, by up to 6.4 dB. The failure is specific to unseen motion directions; unseen Gaussian widths are handled well. |
| **Is the gap due to not knowing the noise level?** | No. Per-σ specialists gain at most 0.25 dB. The kernel is the missing information. |
| **Does a deeper classical prior help?** | Quickly saturating. $K=1\to4$ GMM components adds 1.8 dB; $K=200$ adds 0.02 dB over $K=64$. It improves M2 uniformly but does not change mismatch robustness. |
| **Does prior depth explain texture (H2)?** | No. NAFNet's in-distribution advantage is on **smooth** images; EPLL is slightly better on textured ones. This is the opposite of H2. |
| **Is the deep network stable (H3)?** | Partly. Under a transfer attack, EPLL is 2–17× more stable at σ≥5 (99–100% of cells). At σ=1 it is more stable in distribution (92% of cells) but not under kernel mismatch (38–41%). EPLL's absolute PSNR after the attack stays ahead everywhere. |
| **Did NAFNet overfit?** | Not its training images: on identical conditions its train−test gap is −0.04 dB, like the EPLL control's −0.08 dB. It does overfit the training **kernels** (see the mismatch rows above). Phase 2 measured whether more images help: they do not (§11). |
| **What came after this report?** | Phase 2 trained M3 (USRNet is the most accurate method on the synthetic grid), added protocol v2 and real-blur benchmarks, and showed that more training images do not help NAFNet (§11). Phase 3 tested where the kernel should enter a network: as an input or FiLM condition it hurts on unseen kernel families, through a data step it helps (§12). Full results: `report/final_report.pdf`. |

The headline is neither “classical beats deep” nor the reverse: **physics-awareness is what transfers**, and the data-only network's failure mode is specific and measurable. The exact architectures, data budgets and compute budgets are in §1.7–1.8.

---

## Background: context for a first-time reader

### The problem

A camera captures a sharp image $x$ through blur and noise:

$$
y = Ax + \varepsilon, \qquad \varepsilon \sim \mathcal{N}(0,\sigma^2 I),
$$

where $A$ is convolution with a point-spread function (PSF) — a Gaussian for defocus, a line for motion blur — and $\varepsilon$ is sensor noise. Blurring suppresses high frequencies: the eigenvalues of $A$ decay toward zero, so $A$ has no stable inverse. Trying to invert it directly amplifies noise into garbage. Reconstruction therefore needs a **prior** — an assumption about what natural images look like.

The classical recipe combines the known forward model with a hand-designed prior (smoothness, sparse gradients) and solves an optimization problem. The modern recipe trains a deep network to map blurry images to sharp ones from examples. Both are solving the same inverse problem, but they use very different ingredients. This report asks which ingredient matters when the test condition changes.

### The three arms

| Arm | What it is | Knows $k$? | Knows $\sigma$? | Role |
|---|---|---|---|---|
| **M1** | NAFNet (primary), U-Net (baseline) | No | No | Data-only pole |
| **M2** | Wiener, R–L, FISTA-TV, ADMM-EPLL | Yes | Yes | Physics + shallow learned prior |
| **M3** | USRNet, ISTA-Net, LISTA | Yes | Yes | Physics + deep learned prior; **trained in Phase 2, not in this report** |

M3 is the control that separates two axes that are otherwise confounded: **physics-awareness** (does the method use $k$ and $\sigma$?) and **prior depth** (fixed TV → shallow GMM → deep CNN). Without M3, an M1-vs-M2 difference could be due to either axis.

### The hypotheses

- **H1 — physics-awareness pays off as information degrades.** The gap between M1 and the physics-aware arms should be small with the correct kernel and low noise, and widen with noise, texture complexity, and kernel mismatch.
- **H2 — prior depth matters most on texture.** On piecewise-constant content M2 should be competitive; on natural texture the deep-prior arms should win.
- **H3 — A-awareness buys stability.** A tiny, visually imperceptible perturbation of the observation should break M1 while the physics-aware arms resist it.

### The protocol in one paragraph

BSDS500 luminance images, standard 200/100/200 train/val/test split. Training and in-distribution evaluation use $P_1$: 4 Gaussian kernels ($\sigma_k=0.7,1.2,1.6,2.0$) and 8 motion kernels (length 9/15 px at 0/45/90/135°). Kernel mismatch uses $P_2$-interp (unseen parameters of the same families: Gaussian 0.9/1.4/1.8, motion 11/13 px at 22.5/67.5/112.5/157.5°) and $P_2$-extrap (an unseen family: defocus disks of radius 3/5/7/9 px). Noise levels are $\sigma\in\{0,1,5,15,25\}/255$. Circular boundary handling; each (image, PSF, σ) cell has a seed derived from its names, so every method sees exactly the same $y$; that is 27,000 test cells per method. Model selection uses val only. $\sigma=0$ is excluded from the headline averages because it is an inverse crime (Section 9).

### Metrics, in plain language

- **PSNR (dB, higher is better):** pixel accuracy. It rewards average squared error and is insensitive to perceptual quality.
- **SSIM (0–1, higher is better):** local structural similarity. It is closer to how an image looks than PSNR but still simple.
- **LPIPS (lower is better):** a learned perceptual distance. Two images that look similar score low even if their pixels differ. Reported on a 50-image subset with AlexNet; grayscale images are replicated to three channels.
- **Data-consistency residual $\mathrm{RMSE}(k * \hat{x} - y)$ (lower):** after re-blurring the restoration with the true kernel, does it reproduce the observation? A consistent estimate should leave a residual of about $\sigma$. A large residual means the output does not explain the input.
- **Paired Wilcoxon / Holm:** are the differences consistent across the 200 images? The image is the unit; Holm correction controls the 30 tests.
- **“Blurred” baseline:** the unrestored observation. A method below this line is worse than doing nothing.

### How to read the tables

- σ is in `/255` units throughout. $P_1$ is in-distribution; $P_2$-interp and $P_2$-extrap are mismatch.
- “Best per row” is bold. “Mean σ>0” excludes the noiseless case.
- H3 and LPIPS use smaller seeded subsets (10 and 50 images); their clean PSNRs differ slightly from the full 200-image tables.
- Texture terciles are based on the mean gradient magnitude of the sharp image (edges 0.034 and 0.048).
- The K-sweep uses a 50-image subset and reuses the λ tuned for $K=200$.

### Scope and non-goals

This is a controlled study, not a leaderboard entry. It uses synthetic Gaussian noise and circular boundaries, is non-blind for M2, and trains one seed per model. Real blur (GoPro), blind kernel estimation, and M3 are outside the reported results. Those choices are stated again in Section 10.

---

## 1. Setup

### 1.1 Problem

A sharp image $x$ is observed as

$$
y = Ax + \varepsilon, \qquad \varepsilon \sim \mathcal{N}(0, \sigma^2 I),
$$

where $A$ is circular convolution with a point-spread function (PSF) $k$. Images are BSDS500 luminance in $[0,1]$; observations are clipped to $[0,1]$.

### 1.2 Locked protocol

| Item | Setting |
|---|---|
| Splits | BSDS500 train (200) / val (100) / test (200); all results on the full 200-image test split unless noted |
| Noise grid | $\sigma \in \{0, 1, 5, 15, 25\}/255$ |
| $P_1$ (training, in-distribution test) | Gaussian $\sigma_k \in \{0.7,1.2,1.6,2.0\}$; linear motion of length $\{9,15\}$ px at $\{0,45,90,135\}^\circ$ — 12 kernels |
| $P_2$-interp (unseen parameters, same families) | Gaussian $\sigma_k \in \{0.9,1.4,1.8\}$; motion of length $\{11,13\}$ px at $\{22.5,67.5,112.5,157.5\}^\circ$ — 11 kernels |
| $P_2$-extrap (unseen family) | Defocus disks of radius $\{3,5,7,9\}$ px — 4 kernels |
| Observations | Each (image, PSF, σ) cell has a noise seed derived from its names; every method sees the identical $y$: 27,000 test cells per method |
| Model selection | BSDS500 val only; the test split is never used for selection |

### 1.3 M1: data-only

Networks map $y \mapsto \hat{x}$ and receive neither $k$ nor $\sigma$.

- **NAFNet** (width 32, 17.1 M parameters) is the primary model.
- **U-Net** (7.8 M parameters) is the architecture baseline.

Both are trained once on $P_1$ × all noise levels with $128^2$ patches; kernel and noise level are drawn uniformly per patch. Optimiser: AdamW, L2 loss, batch 16, learning rate $2\times10^{-4}$ with 1k-iteration warm-up and cosine decay, 100k iterations. The checkpoint with the highest mean PSNR over the 60-cell grid on a fixed 10-image val subset is kept (NAFNet 29.67 dB at 98k iterations; U-Net 28.43 dB at 94k). Training took 2.8 h and 0.5 h on an RTX 3090 Ti.

Five per-σ specialists are fine-tuned from the NAFNet checkpoint for 10k iterations each at a single noise level; they measure how much knowing σ would help.

### 1.4 M2: physics-aware classical ML

Solvers receive the true $k$ and $\sigma$.

- **Wiener filter** — closed form, noise-level regularisation; not tuned.
- **Richardson–Lucy** — 30 iterations; not tuned.
- **FISTA-TV** — FISTA with an isotropic TV prior, 100 outer and 30 inner ADMM iterations.
- **ADMM-EPLL (primary)** — half-quadratic splitting with the EPLL patch prior (Zoran & Weiss, 2011): a 200-component full-covariance GMM on $8\times8$ zero-mean patches, fitted by EM on 100k patches from BSDS500 train (7 minutes on CPU). Ten iterations; the denoiser strength decreases geometrically from $49/255$ to $\max(\sigma,1/255)$ and the penalty is $\beta_t = \lambda/s_t^2$ (the IRCNN/DPIR schedule). Patch stride 1 in the reported runs.

The regularisation weight $\lambda$ of FISTA-TV and ADMM-EPLL is tuned per noise level on the same 10 val images over $P_1$: 10 multiples ($2^{-5}$–$2^{4}$) of a default value, chosen by mean val PSNR. M2 therefore uses five scalars per method, against the millions of M1 weights. The selected EPLL $\lambda$ equals the DPIR default $0.23\sigma^2$ at every $\sigma>0$.

### 1.5 Implementation notes

- **EPLL schedule.** The first ADMM-EPLL used a penalty schedule starting at $\beta_0=1$. Since $|\hat{k}(\omega)|^2\le1$, the $x$-update barely moved away from the blurred input, and the solver gained under 1 dB even without noise. It was replaced with the schedule above. On the same noiseless motion-blur cell, the corrected solver reaches 35.2 dB instead of 21.9 dB (blurred input: 21.4 dB).
- **GPU port.** FISTA-TV and ADMM-EPLL were ported operation-for-operation to PyTorch. Against the NumPy reference on a full-size image, the maximum pixel difference is $10^{-13}$ (FISTA-TV) and $2\times10^{-7}$ (ADMM-EPLL, float32 patch arithmetic). Per $481\times321$ image, FISTA-TV takes 2.1 s on the GPU vs. 69 s on one CPU core, and ADMM-EPLL 0.8 s vs. 30–40 s (CPU comparison used stride 2).

### 1.6 Metrics and statistics

PSNR and SSIM against the sharp image, and the data-consistency residual $\mathrm{RMSE}(k * \hat{x} - y)$. LPIPS (AlexNet; grayscale replicated to three channels) is reported on a seeded 50-image test subset (Section 8). Stability under small perturbations (H3) is measured with a transfer attack (Section 7).

Paired comparisons use the image as the unit: each image's PSNR is averaged over the PSFs of a set, giving 200 pairs per (set, σ). We report the mean and median difference, the fraction of images won, and Wilcoxon signed-rank p-values with Holm correction over all 30 tests.

### 1.7 Architectures

All learned models operate on single-channel luminance. The M1 networks predict a residual added to the input; M2 has no neural network.

| Method | Architecture | Depth / blocks | Parameters | Inputs | Output |
|---|---|---|---:|---|---|
| **NAFNet** (M1 primary) | 4-level U-Net, width 32 | encoder blocks `[1,1,1,28]` + 1 middle + decoder `[1,1,1,1]` = **36 NAFBlocks**; 4 down / 4 up; 226 conv layers, 72 LayerNorm2d | **17.1 M** | $y$ (1×H×W) | $\hat{x}=y+\text{residual}$ |
| **U-Net** (M1 baseline) | 4-level U-Net, width 32 | two 3×3 conv+ReLU per level; max-pool down, transposed-conv up, skip connections; 23 conv layers (19 conv + 4 transposed) | **7.8 M** | $y$ | $\hat{x}=y+\text{residual}$ |
| **Wiener** (M2) | no network | closed-form Fourier filter | 0 | $y,k,\sigma$ | $\hat{x}$ |
| **Richardson–Lucy** (M2) | no network | 30 multiplicative iterations | 0 | $y,k$ | $\hat{x}$ |
| **FISTA-TV** (M2) | no network | 100 outer FISTA × 30 inner ADMM for the TV prox | 0 | $y,k,\sigma,\lambda$ | $\hat{x}$ |
| **ADMM-EPLL** (M2) | no network | 10 HQS iterations; GMM prior with 200 components on 8×8 patches | 0 network; GMM prior | $y,k,\sigma,\lambda$ | $\hat{x}$ |
| **USRNet** (M3) | unrolled HQS | 8 iterations; closed-form FFT data module + 3-scale ResUNet prior + hyperparameter MLP | not trained in Phase 1 | $y,k,\sigma$ | $\hat{x}$ |
| **ISTA-Net** (M3) | unrolled ISTA | 10 phases; learned analysis/synthesis CNNs; soft threshold | not trained in Phase 1 | $y,k,\sigma$ | $\hat{x}$ |
| **LISTA** (M3) | unrolled ISTA | 10 iterations; shared 1×1 analysis/synthesis; learnable step/threshold | not trained in Phase 1 | $y,k,\sigma$ | $\hat{x}$ |

**NAFBlock.** LayerNorm2d → 1×1 conv → 3×3 depthwise conv → SimpleGate (multiply the two channel halves) → simplified channel attention (global pool + 1×1 conv) → 1×1 conv, added back with a learned scale $\beta$; then LayerNorm2d → 1×1 conv → SimpleGate → 1×1 conv, added with $\gamma$. There is no ReLU/GELU: the gating multiplies channels. The 36 blocks are distributed across scales, with 28 at the deepest encoder level; the network is not 36 sequential layers.

**M2 has no trained network.** Wiener is a closed-form linear filter; Richardson–Lucy is an iterative maximum-likelihood update; FISTA-TV and ADMM-EPLL are iterative solvers around a fixed prior. The only learned object in M2 is the GMM prior (200 components, full covariance, zero-mean 8×8 patches, EM on clean patches). The K-sweep replaces that prior with $K=1,4,16,64,200$ components while keeping the solver fixed.

**M3** was not trained in Phase 1; the rows above are implementation details. It was trained in Phase 2 (USRNet 4.5 M, ISTA-Net 0.19 M, LISTA 117 parameters; see the final report). The budgets in §1.8 are the Phase 1 plan.

### 1.8 Training and testing budgets

#### Data budget

| Component | Unique images | Sampled data | Conditions |
|---|---:|---|---|
| NAFNet | 200 train | ≈1.57 M patches (98k iterations × batch 16) | 12 $P_1$ kernels × 5 noise levels; 128×128 random crops; rot90 + flip before degradation; kernel and σ drawn per patch |
| U-Net | 200 train | ≈1.50 M patches (94k × 16) | same protocol |
| 5 per-σ NAFNet specialists | 200 train | 160k patches each; 800k total | 10k iterations each at one σ; 12 $P_1$ kernels |
| EPLL/GMM prior | 200 train | **100,000 clean 8×8 patches** | DC removed; EM; one prior per $K$ |
| M2 solvers | — | **no training** | λ selected on val only |
| M3 | — | **not trained in Phase 1** | planned 30k iterations |

The 1.57 M patches are **samples, not independent images**: they are random crops from the same 200 training images, re-degraded with a freshly drawn kernel and noise level. The GMM is trained on clean patches only; it never sees a degraded image.

#### Training budget

| Component | Iterations | Batch | Optimiser / schedule | Wall time |
|---|---:|---:|---|---|
| NAFNet | 100k max; best at 98k | 16 | AdamW, lr $2\times10^{-4}$, wd $10^{-4}$, 1k warm-up + cosine, grad clip 1.0, L2 loss, early stop patience 4 | **2.8 h** on RTX 3090 Ti |
| U-Net | 100k max; best at 94k | 16 | same | **0.5 h** on RTX 3090 Ti |
| 5 per-σ specialists | 10k each | 16 | fine-tune from the NAFNet checkpoint | ≈1.4 h total (linear estimate) |
| GMM, $K=200$ | 20 EM iterations | 100k patches | EM | **7 min CPU** |
| GMM, $K$-sweep | 20 EM iterations each | 100k patches | EM | not separately timed; smaller $K$ is faster |
| M3 | planned 30k | 8 | AdamW, lr $10^{-4}$ | not trained in Phase 1 |

**Checkpoint selection.** M1 keeps the checkpoint with the highest mean PSNR over the 60-cell $P_1$ grid on a fixed **10-image val subset**; validation runs every 2k iterations. The test split is never used for selection. **λ selection** for M2 uses the same 10 val images over $P_1$ (12 kernels × 5 σ = 600 cells) and 10 candidate values, i.e. 6,000 solver runs per method; it is hyperparameter selection, not training.

#### Testing budget

| Experiment | Images | Cells per method | Methods | Approximate cost |
|---|---:|---:|---:|---|
| Main grid | 200 test | 27,000 (27 kernels × 5 σ) | 6 | M1 negligible; EPLL ≈6 GPU-h, FISTA ≈16 GPU-h (0.8 / 2.1 s per image) |
| M1 checkpoint validation | 10 val | 600 per check | 2 | 50 checks; negligible |
| M2 λ tuning | 10 val | 600 × 10 λ | 2 | ≈1.3 GPU-h (EPLL), ≈3.5 GPU-h (FISTA) |
| GMM $K$-sweep | 50 test | 5,400 per $K$ (27 × 4 σ) | 1 | 5 $K$ = 27,000 EPLL solves ≈6 GPU-h |
| LPIPS | 50 test | 5,400 (27 × 4 σ) | 6 | ≈1.2 GPU-h (EPLL), ≈3.2 GPU-h (FISTA); M1 negligible |
| H3 stability | 10 test | 3,240 (27 × 4 σ × 3 ε) | 2 | ≈45 min GPU for the M2 solves, plus 20-step PGD on M1 |
| Texture (H2) | 200 test | reuses main grid | — | no extra inference |

“Cells” means image × PSF × σ, or image × PSF × σ × ε for H3. Costs are **single-GPU equivalents**; the actual runs were sharded across processes. M1 inference is milliseconds per image; the M2 iterative solvers dominate evaluation.

**Compute summary.** Training is ≈4.7 GPU-hours (NAFNet 2.8 + U-Net 0.5 + specialists ≈1.4) plus a few CPU minutes for the GMM. Evaluation is ≈30–40 GPU-hours single-GPU equivalent, dominated by FISTA-TV and ADMM-EPLL on the 27,000-cell grid, plus the K-sweep and H3. The proposal’s original 10–20 GPU-hour estimate covered a smaller grid; the full M1/M2 evaluation is larger.

---

## 2. Main results

Table 1 and Figure 1 give PSNR for every method, PSF set and noise level $\sigma>0$. Table 2 gives SSIM. $\sigma=0$ is treated separately in Section 9.

### Table 1 — Mean test PSNR (dB)

Mean over 200 images and all PSFs of the set. Best restored result per row in bold. “Blurred” is the unrestored observation.

| Set | σ | Blurred | Wiener | R–L | FISTA-TV | ADMM-EPLL | U-Net | NAFNet |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| $P_1$ | 1 | 24.52 | 25.38 | 27.98 | 31.00 | **31.89** | 29.56 | 31.00 |
| $P_1$ | 5 | 23.93 | 23.37 | 25.10 | 27.02 | 27.82 | 27.44 | **28.04** |
| $P_1$ | 15 | 21.26 | 21.09 | 19.27 | 24.91 | 25.51 | 25.56 | **25.92** |
| $P_1$ | 25 | 18.69 | 18.38 | 15.80 | 23.98 | 24.49 | 24.64 | **24.95** |
| $P_2$-interp | 1 | 24.09 | 24.74 | 27.27 | 30.34 | **31.24** | 24.92 | 24.85 |
| $P_2$-interp | 5 | 23.58 | 23.53 | 25.11 | 26.76 | **27.48** | 24.72 | 24.79 |
| $P_2$-interp | 15 | 21.09 | 21.16 | 19.56 | 24.75 | **25.29** | 24.35 | 24.51 |
| $P_2$-interp | 25 | 18.60 | 18.41 | 16.04 | 23.82 | **24.32** | 23.94 | 24.13 |
| $P_2$-extrap | 1 | 22.57 | 23.27 | 24.74 | 27.67 | **28.83** | 23.00 | 22.90 |
| $P_2$-extrap | 5 | 22.22 | 22.97 | 23.98 | 24.86 | **25.50** | 23.58 | 23.62 |
| $P_2$-extrap | 15 | 20.26 | 20.74 | 21.05 | 23.48 | **23.91** | 23.35 | 23.44 |
| $P_2$-extrap | 25 | 18.08 | 18.06 | 18.51 | 22.79 | **23.27** | 23.02 | 23.15 |

![Figure 1: mean test PSNR vs noise level](generated/figure1_psnr_vs_sigma.png)

*Figure 1 — Mean test PSNR vs. noise level. M2 in blue/teal, M1 in red/magenta. On $P_1$ NAFNet and ADMM-EPLL nearly coincide; on both $P_2$ sets the M1 curves collapse towards the blurred input at low noise, while the M2 solvers keep their gain.*

### 2.1 In distribution ($P_1$)

NAFNet and ADMM-EPLL are within 0.05 dB of each other on average over $\sigma>0$ (27.48 vs. 27.43 dB), but the ranking depends on the noise level:

- EPLL wins at $\sigma=1/255$ (+0.88 dB on every one of the 200 images).
- NAFNet wins at $\sigma\ge5/255$ by 0.22–0.46 dB, on 97–100% of images.
- FISTA-TV is about 1 dB behind NAFNet at $\sigma\ge5/255$ and tied at $\sigma=1/255$.
- The untuned baselines fare poorly once noise is present on $P_1$: Wiener scores below the blurred input at every $\sigma\ge5/255$, and Richardson–Lucy at $\sigma\ge15/255$.

### Table 2 — Mean test SSIM

Best restored result per row in bold.

| Set | σ | Wiener | R–L | FISTA-TV | ADMM-EPLL | U-Net | NAFNet |
|---|---:|---:|---:|---:|---:|---:|---:|
| $P_1$ | 1 | 0.584 | 0.808 | 0.878 | **0.900** | 0.861 | 0.889 |
| $P_1$ | 5 | 0.492 | 0.599 | 0.754 | 0.790 | 0.785 | **0.802** |
| $P_1$ | 15 | 0.460 | 0.285 | 0.660 | 0.692 | 0.702 | **0.717** |
| $P_1$ | 25 | 0.428 | 0.171 | 0.618 | 0.643 | 0.657 | **0.672** |
| $P_2$-interp | 1 | 0.556 | 0.795 | 0.871 | **0.894** | 0.694 | 0.691 |
| $P_2$-interp | 5 | 0.498 | 0.603 | 0.748 | **0.780** | 0.686 | 0.690 |
| $P_2$-interp | 15 | 0.464 | 0.288 | 0.655 | **0.682** | 0.656 | 0.666 |
| $P_2$-interp | 25 | 0.431 | 0.172 | 0.611 | **0.635** | 0.628 | 0.640 |
| $P_2$-extrap | 1 | 0.475 | 0.672 | 0.777 | **0.820** | 0.593 | 0.589 |
| $P_2$-extrap | 5 | 0.480 | 0.580 | 0.656 | **0.687** | 0.612 | 0.616 |
| $P_2$-extrap | 15 | 0.493 | 0.347 | 0.590 | **0.613** | 0.593 | 0.600 |
| $P_2$-extrap | 25 | 0.482 | 0.226 | 0.558 | **0.582** | 0.574 | 0.583 |

### 2.2 Under kernel mismatch ($P_2$)

ADMM-EPLL is best in every row of both $P_2$ sets. The margin over NAFNet is largest at low noise (+6.4 dB on $P_2$-interp and +5.9 dB on $P_2$-extrap at $\sigma=1/255$) and shrinks to +0.1–0.2 dB at $\sigma=25/255$, where noise rather than blur limits everyone. Every EPLL-vs-NAFNet difference on $P_2$ is significant after Holm correction ($p<10^{-4}$). Even TV, a prior with essentially one parameter, beats both networks on $P_2$ up to $\sigma=15/255$.

### Table 3 — Paired comparisons against NAFNet

Difference = M2 − NAFNet, dB. Unit: image (PSNR averaged over the set’s PSFs), $n=200$. “Win” is the percentage of images where the M2 solver is better; $p$ is the Wilcoxon signed-rank test, Holm-adjusted over 30 tests (the $\sigma=0$ tests are included in the correction but not shown).

**ADMM-EPLL − NAFNet**

| Set | σ | mean | median | win % | $p_{\mathrm{Holm}}$ |
|---|---:|---:|---:|---:|---:|
| $P_1$ | 1 | +0.88 | +0.82 | 100 | $<10^{-4}$ |
| $P_1$ | 5 | −0.22 | −0.19 | 3 | $<10^{-4}$ |
| $P_1$ | 15 | −0.40 | −0.36 | 0 | $<10^{-4}$ |
| $P_1$ | 25 | −0.46 | −0.42 | 0 | $<10^{-4}$ |
| $P_2$-interp | 1 | +6.39 | +6.34 | 100 | $<10^{-4}$ |
| $P_2$-interp | 5 | +2.68 | +2.66 | 100 | $<10^{-4}$ |
| $P_2$-interp | 15 | +0.77 | +0.75 | 100 | $<10^{-4}$ |
| $P_2$-interp | 25 | +0.19 | +0.18 | 82 | $<10^{-4}$ |
| $P_2$-extrap | 1 | +5.93 | +5.79 | 100 | $<10^{-4}$ |
| $P_2$-extrap | 5 | +1.88 | +1.82 | 100 | $<10^{-4}$ |
| $P_2$-extrap | 15 | +0.47 | +0.45 | 99 | $<10^{-4}$ |
| $P_2$-extrap | 25 | +0.12 | +0.13 | 83 | $<10^{-4}$ |

**FISTA-TV − NAFNet**

| Set | σ | mean | median | win % | $p_{\mathrm{Holm}}$ |
|---|---:|---:|---:|---:|---:|
| $P_1$ | 1 | +0.00 | +0.05 | 57 | 0.279 |
| $P_1$ | 5 | −1.02 | −0.93 | 0 | $<10^{-4}$ |
| $P_1$ | 15 | −1.01 | −0.93 | 0 | $<10^{-4}$ |
| $P_1$ | 25 | −0.97 | −0.91 | 0 | $<10^{-4}$ |
| $P_2$-interp | 1 | +5.49 | +5.43 | 100 | $<10^{-4}$ |
| $P_2$-interp | 5 | +1.96 | +1.96 | 100 | $<10^{-4}$ |
| $P_2$-interp | 15 | +0.24 | +0.29 | 78 | $<10^{-4}$ |
| $P_2$-interp | 25 | −0.30 | −0.25 | 2 | $<10^{-4}$ |
| $P_2$-extrap | 1 | +4.77 | +4.69 | 100 | $<10^{-4}$ |
| $P_2$-extrap | 5 | +1.24 | +1.17 | 100 | $<10^{-4}$ |
| $P_2$-extrap | 15 | +0.04 | +0.06 | 64 | 0.0003 |
| $P_2$-extrap | 25 | −0.36 | −0.33 | 0 | $<10^{-4}$ |

---

## 3. Qualitative results

Figure 2 shows restorations for four test cells. To avoid picking favourable examples, each row uses the test image whose ADMM-EPLL − NAFNet PSNR difference is the median over the 200 test images for that cell, and the crop is the $160\times160$ window with the most detail in the sharp image. Nothing was chosen by eye. PSNR is computed on the full image and matches the evaluation files exactly.

| Case | Sharp | Observed | Wiener | FISTA-TV | ADMM-EPLL | NAFNet |
|---|---|---|---|---|---|---|
| **In distribution**<br>$P_1$ motion, 15 px at 45°, σ=5<br>test 181021.jpg | <img src="generated/qualitative/P1_motion_l15_a45_s5_sharp.png" width="135"> | <img src="generated/qualitative/P1_motion_l15_a45_s5_observed.png" width="135"><br>19.95 | <img src="generated/qualitative/P1_motion_l15_a45_s5_wiener.png" width="135"><br>22.34 | <img src="generated/qualitative/P1_motion_l15_a45_s5_fista.png" width="135"><br>26.24 | <img src="generated/qualitative/P1_motion_l15_a45_s5_epll.png" width="135"><br>28.26 | <img src="generated/qualitative/P1_motion_l15_a45_s5_nafnet.png" width="135"><br>**28.43** |
| **Unseen motion**<br>$P_2$-interp, 13 px at 67.5°, σ=1<br>test 185092.jpg | <img src="generated/qualitative/P2_interp_motion_l13_a67.5_s1_sharp.png" width="135"> | <img src="generated/qualitative/P2_interp_motion_l13_a67.5_s1_observed.png" width="135"><br>27.27 | <img src="generated/qualitative/P2_interp_motion_l13_a67.5_s1_wiener.png" width="135"><br>26.55 | <img src="generated/qualitative/P2_interp_motion_l13_a67.5_s1_fista.png" width="135"><br>33.42 | <img src="generated/qualitative/P2_interp_motion_l13_a67.5_s1_epll.png" width="135"><br>**34.23** | <img src="generated/qualitative/P2_interp_motion_l13_a67.5_s1_nafnet.png" width="135"><br>26.34 |
| **Unseen family**<br>$P_2$-extrap defocus, radius 7 px, σ=5<br>test 78098.jpg | <img src="generated/qualitative/P2_extrap_defocus_r7_s5_sharp.png" width="135"> | <img src="generated/qualitative/P2_extrap_defocus_r7_s5_observed.png" width="135"><br>17.17 | <img src="generated/qualitative/P2_extrap_defocus_r7_s5_wiener.png" width="135"><br>19.14 | <img src="generated/qualitative/P2_extrap_defocus_r7_s5_fista.png" width="135"><br>19.49 | <img src="generated/qualitative/P2_extrap_defocus_r7_s5_epll.png" width="135"><br>**20.12** | <img src="generated/qualitative/P2_extrap_defocus_r7_s5_nafnet.png" width="135"><br>18.48 |
| **High noise**<br>$P_2$-interp Gaussian $\sigma_k=1.4$, σ=15<br>test 250087.jpg | <img src="generated/qualitative/P2_interp_gaussian_sigma1.4_s15_sharp.png" width="135"> | <img src="generated/qualitative/P2_interp_gaussian_sigma1.4_s15_observed.png" width="135"><br>23.01 | <img src="generated/qualitative/P2_interp_gaussian_sigma1.4_s15_wiener.png" width="135"><br>23.19 | <img src="generated/qualitative/P2_interp_gaussian_sigma1.4_s15_fista.png" width="135"><br>27.72 | <img src="generated/qualitative/P2_interp_gaussian_sigma1.4_s15_epll.png" width="135"><br>28.84 | <img src="generated/qualitative/P2_interp_gaussian_sigma1.4_s15_nafnet.png" width="135"><br>**29.14** |

*Figure 2 — Restorations on four test cells ($160\times160$ crops; the red-framed inset in the observed image is the blur kernel). Numbers are full-image PSNR (dB); the best restoration per row is in bold. Each image is the median case of its cell for the ADMM-EPLL − NAFNet difference, not a hand-picked example.*

- **In distribution (row 1):** NAFNet and ADMM-EPLL are visually and numerically close. FISTA-TV shows the flat, cartoon-like regions typical of TV, and Wiener leaves visible noise and ringing.
- **Unseen motion direction (row 2):** NAFNet does not undo the 67.5° smear. It adds streaky artifacts instead and scores 0.9 dB below the unrestored observation. Both physics-aware solvers remove the smear and gain 6–7 dB.
- **Unseen defocus (row 3, a hard image with fine texture):** every method struggles. The M2 solvers recover more edge structure, at the cost of some ringing; NAFNet leaves a soft, only partly deblurred result.
- **High noise (row 4):** NAFNet, FISTA-TV and ADMM-EPLL are close, and NAFNet’s output is the cleanest; this is the regime where knowing the kernel matters least.

---

## 4. Kernel mismatch

Table 4 summarises each method’s PSNR averaged over $\sigma>0$ on each set, the change from $P_1$, and the gain over the blurred input. The gain column corrects for the sets being of different difficulty: the blurred input itself is 0.26 dB worse on $P_2$-interp and 1.32 dB worse on $P_2$-extrap.

### Table 4 — Kernel-mismatch summary

Mean over $\sigma\in\{1,5,15,25\}/255$. Δ is the change from $P_1$; “gain” is PSNR minus the blurred input.

| Method | Arm | $P_1$ PSNR | $P_2$-interp PSNR | Δ | $P_2$-extrap PSNR | Δ | Gain $P_1$ | Gain $P_2$-int | Gain $P_2$-ext |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Blurred input | – | 22.10 | 21.84 | −0.26 | 20.78 | −1.32 | – | – | – |
| Wiener | M2 | 22.06 | 21.96 | −0.10 | 21.26 | −0.80 | −0.04 | +0.12 | +0.48 |
| Richardson–Lucy | M2 | 22.04 | 22.00 | −0.04 | 22.07 | +0.03 | −0.06 | +0.16 | +1.29 |
| FISTA-TV | M2 | 26.73 | 26.42 | −0.31 | 24.70 | −2.03 | +4.63 | +4.58 | +3.92 |
| ADMM-EPLL | M2 | 27.43 | 27.08 | −0.35 | 25.38 | −2.05 | +5.33 | +5.24 | +4.60 |
| U-Net | M1 | 26.80 | 24.48 | −2.32 | 23.24 | −3.56 | +4.70 | +2.64 | +2.45 |
| NAFNet | M1 | 27.48 | 24.57 | −2.91 | 23.28 | −4.20 | +5.38 | +2.73 | +2.49 |
| USRNet (Phase 2) | M3 | 27.70 | 27.35 | −0.35 | 25.61 | −2.09 | +5.60 | +5.51 | +4.83 |
| ISTA-Net (Phase 2) | M3 | 25.92 | 25.63 | −0.29 | 23.98 | −1.94 | +3.82 | +3.79 | +3.19 |
| LISTA (Phase 2) | M3 | 23.99 | 23.79 | −0.20 | 22.75 | −1.24 | +1.89 | +1.95 | +1.96 |

The M2 solvers keep almost all of their gain on unseen kernels: ADMM-EPLL goes from +5.33 dB on $P_1$ to +5.24 dB on $P_2$-interp and +4.60 dB on the unseen defocus family. NAFNet’s gain halves, from +5.38 to +2.73 and +2.49 dB, and U-Net behaves the same way. The two architectures differ by about 0.7 dB on $P_1$ but by less than 0.1 dB on $P_2$: under mismatch, the better architecture does not help. The M3 rows were added after Phase 2 trained the unrolled networks on the same cells (30k iterations, the protocol's M3 budget): USRNet, a deep prior inside a solver, keeps its gain like ADMM-EPLL (+5.60 → +5.51 / +4.83 dB) and is the most accurate method on every set.

### 4.1 Where M1 fails

### Table 5 — Mean test PSNR by kernel family (mean over σ > 0)

Best in bold.

| Set | Family | Blurred | Wiener | R–L | FISTA-TV | ADMM-EPLL | U-Net | NAFNet |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| $P_1$ | gaussian | 23.52 | 23.20 | 23.43 | 27.45 | 28.14 | 27.94 | **28.43** |
| $P_1$ | motion | 21.39 | 21.48 | 21.34 | 26.37 | **27.07** | 26.23 | 27.00 |
| $P_2$-interp | gaussian | 23.34 | 23.01 | 23.41 | 27.29 | **27.89** | 27.34 | 27.70 |
| $P_2$-interp | motion | 21.28 | 21.57 | 21.46 | 26.09 | **26.78** | 23.41 | 23.40 |
| $P_2$-extrap | defocus | 20.78 | 21.26 | 22.07 | 24.70 | **25.38** | 23.24 | 23.28 |

On Gaussian kernels NAFNet generalises well: unseen widths cost it 0.7 dB, and it stays within 0.2 dB of EPLL. The failure is on motion blur. Motion kernels at the unseen angles 22.5°, 67.5°, … cost NAFNet 3.6 dB, leaving it only +2.1 dB above the blurred input (23.40 vs. 21.28 dB, while EPLL reaches 26.78 dB). The network learned to undo the eight training motion directions, not motion blur in general. On defocus, which it never saw, NAFNet recovers 2.5 dB, against EPLL’s 4.6 dB.

### 4.2 Data consistency

### Table 6 — Residual $\mathrm{RMSE}(k * \hat{x} - y) \times 255$

For a consistent estimate this is about $\sigma\times255$.

| Set | σ | Wiener | R–L | FISTA-TV | ADMM-EPLL | U-Net | NAFNet |
|---|---:|---:|---:|---:|---:|---:|---:|
| $P_1$ | 1 | 0.93 | 1.21 | 0.87 | 0.85 | 1.52 | 1.13 |
| $P_1$ | 5 | 4.54 | 4.23 | 4.60 | 4.74 | 4.91 | 4.78 |
| $P_1$ | 15 | 18.00 | 12.42 | 14.27 | 14.54 | 14.51 | 14.46 |
| $P_1$ | 25 | 32.65 | 20.66 | 24.13 | 24.08 | 23.98 | 23.97 |
| $P_2$-interp | 1 | 1.05 | 1.26 | 0.90 | 0.88 | 4.13 | 3.92 |
| $P_2$-interp | 5 | 4.70 | 4.40 | 4.68 | 4.80 | 6.34 | 6.10 |
| $P_2$-interp | 15 | 18.27 | 12.87 | 14.38 | 14.62 | 15.01 | 14.94 |
| $P_2$-interp | 25 | 32.95 | 21.26 | 24.19 | 24.16 | 24.30 | 24.28 |
| $P_2$-extrap | 1 | 1.24 | 1.37 | 0.99 | 0.94 | 2.89 | 2.95 |
| $P_2$-extrap | 5 | 5.20 | 4.84 | 4.92 | 4.91 | 5.58 | 5.46 |
| $P_2$-extrap | 15 | 19.46 | 14.13 | 14.71 | 14.73 | 14.95 | 14.90 |
| $P_2$-extrap | 25 | 34.40 | 23.25 | 24.39 | 24.28 | 24.41 | 24.38 |

A restoration consistent with the observation should leave a residual close to the noise level $\sigma$. On $P_1$, FISTA-TV, ADMM-EPLL and both networks are close to it. Under mismatch at low noise, the M1 outputs are inconsistent with the observation: at $\sigma=1/255$ on $P_2$-interp, NAFNet’s residual is 3.9, against 0.9 for FISTA-TV and ADMM-EPLL. In other words, the network returns an image that, re-blurred with the true kernel, does not reproduce what was observed. The M2 solvers enforce this consistency by construction, and so does M3: USRNet's residual at σ = 1/255 is 0.93 / 0.95 / 0.97 on $P_1$ / $P_2$-interp / $P_2$-extrap.

---

## 5. Ablations

### 5.1 Does M1 lose because it does not know σ?

M2 is given the true noise level; M1 is not. Table 7 compares the single NAFNet with specialists fine-tuned for one noise level each and evaluated at that level. Knowing σ gains at most 0.25 dB (on $P_1$ at $\sigma=1/255$), essentially nothing elsewhere, and slightly hurts on $P_2$. The noise level is not the missing information. The kernel is, which only physics-aware methods use.

### Table 7 — Per-noise-level oracle

Single NAFNet vs. a specialist fine-tuned at that σ (test PSNR, dB).

| σ | $P_1$ single | $P_1$ spec. | Δ | $P_2$-interp single | $P_2$-interp spec. | Δ | $P_2$-extrap single | $P_2$-extrap spec. | Δ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 31.00 | 31.25 | +0.25 | 24.85 | 24.75 | −0.11 | 22.90 | 22.80 | −0.10 |
| 5 | 28.04 | 28.11 | +0.08 | 24.79 | 24.72 | −0.07 | 23.62 | 23.58 | −0.04 |
| 15 | 25.92 | 25.94 | +0.02 | 24.51 | 24.51 | −0.01 | 23.44 | 23.40 | −0.03 |
| 25 | 24.95 | 24.97 | +0.02 | 24.13 | 24.12 | −0.01 | 23.15 | 23.16 | +0.01 |

### 5.2 Prior capacity (GMM K-sweep)

Table 8 and Figure 3 run ADMM-EPLL with GMM priors of $K\in\{1,4,16,64,200\}$ components on a seeded 50-image subset of the test split, all with the λ values tuned for $K=200$.

### Table 8 — ADMM-EPLL with K-component GMM priors

50-image test subset, test PSNR in dB.

| K | $P_1$ σ=1 | $P_1$ σ=5 | $P_1$ σ=15 | $P_1$ σ=25 | Mean $P_1$ | Mean $P_2$-int | Mean $P_2$-ext |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 28.92 | 25.44 | 23.80 | 23.15 | 25.33 | 25.03 | 23.69 |
| 4 | 31.35 | 27.49 | 25.33 | 24.37 | 27.13 | 26.82 | 25.19 |
| 16 | 31.74 | 27.78 | 25.54 | 24.53 | 27.40 | 27.07 | 25.40 |
| 64 | 31.92 | 27.90 | 25.62 | 24.60 | 27.51 | 27.18 | 25.47 |
| 200 | 31.96 | 27.92 | 25.63 | 24.60 | 27.53 | 27.19 | 25.48 |

![Figure 3: ADMM-EPLL PSNR vs GMM capacity](generated/figure3_ksweep.png)

*Figure 3 — ADMM-EPLL test PSNR as a function of prior capacity.*

Capacity helps quickly and then saturates. Going from a single Gaussian ($K=1$, a linear patch prior) to $K=4$ components adds 1.8 dB on $P_1$ (mean over $\sigma>0$); further steps add 0.27 dB (4 → 16), 0.11 dB (16 → 64) and 0.02 dB (64 → 200). The same curve appears on both $P_2$ sets, and the gap between $P_1$ and $P_2$-extrap stays between 1.6 and 2.1 dB for every $K$: a deeper GMM prior improves the M2 solver uniformly but does not change its robustness to kernel mismatch, which comes from the known forward operator. Within the GMM family, $K=200$ is past the point of diminishing returns.

---

## 6. Texture (H2)

**Hypothesis H2:** prior depth matters most on texture. On piecewise-constant content M2 should be competitive, and on natural texture the deep-prior arms should win.

Each test image gets one texture score, the mean gradient magnitude of its sharp luminance image. The 200 test images are split into terciles (edges 0.034 and 0.048). For every method, PSNR is averaged per image over the PSFs of a set and over $\sigma>0$. The paired difference NAFNet − ADMM-EPLL (deep vs. shallow learned prior) is related to texture by Spearman correlation over the 200 images.

### Table 9 — Mean test PSNR (dB) by texture tercile (mean over σ > 0)

| Set | Texture | Blurred | FISTA-TV | ADMM-EPLL | U-Net | NAFNet | NAFNet − EPLL | EPLL − FISTA |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| $P_1$ | low | 23.95 | 29.40 | 30.19 | 29.63 | 30.34 | +0.15 | +0.80 |
|  | medium | 22.11 | 26.65 | 27.33 | 26.71 | 27.38 | +0.05 | +0.68 |
|  | high | 20.22 | 24.10 | 24.72 | 24.02 | 24.67 | -0.04 | +0.62 |
| $P_2$-interp | low | 23.71 | 29.16 | 29.88 | 27.38 | 27.47 | -2.41 | +0.72 |
|  | medium | 21.85 | 26.34 | 26.99 | 24.35 | 24.41 | -2.58 | +0.65 |
|  | high | 19.94 | 23.71 | 24.33 | 21.68 | 21.79 | -2.53 | +0.62 |
| $P_2$-extrap | low | 22.71 | 27.56 | 28.24 | 26.13 | 26.16 | -2.08 | +0.69 |
|  | medium | 20.76 | 24.57 | 25.26 | 23.09 | 23.13 | -2.14 | +0.69 |
|  | high | 18.85 | 21.93 | 22.59 | 20.44 | 20.50 | -2.08 | +0.66 |

| Set | Spearman ρ (texture, NAFNet − EPLL) | p | low vs high tercile, Mann–Whitney p |
|---|---:|---:|---:|
| $P_1$ | -0.545 | 7.7e-17 | 2.2e-12 |
| $P_2$-interp | -0.086 | 0.23 | 0.15 |
| $P_2$-extrap | +0.027 | 0.7 | 0.93 |

- **In distribution, the deep prior's advantage comes from smooth images.** NAFNet leads ADMM-EPLL by 0.15 dB on low-texture images and trails it by 0.04 dB on high-texture ones. The trend is strong and significant (ρ = −0.55, $p\approx10^{-16}$). This is the opposite of H2.
- **The learned GMM's margin over TV also shrinks slightly with texture** (+0.80 → +0.62 dB on $P_1$), again against H2's prediction for the classical prior ladder.
- **Under kernel mismatch, texture plays no role.** The 2.1–2.6 dB deficit of NAFNet is the same in every tercile ($p=0.23$ and $0.7$).

**Verdict:** H2 is not supported for M1 vs. M2. Mean gradient magnitude is a simple texture measure.

**With M3 (Phase 2).** M3 lets us test H2 as stated, a deep prior against a shallow one with the same physics. USRNet beats ADMM-EPLL by +0.28 / +0.27 / +0.27 dB on the low / medium / high texture terciles of $P_1$ (Spearman ρ = −0.04 between texture and USRNet − EPLL, p = 0.59; the same holds on both $P_2$ sets). The deep prior helps everywhere, not specifically on texture, so H2 stays unsupported. USRNet's lead over NAFNet grows from +0.13 dB (low texture) to +0.32 dB (high texture) on $P_1$, the weak in-distribution texture effect seen for EPLL. (`scripts/analyze_m3_phase1.py`)

---

## 7. Stability under small perturbations (H3)

**Hypothesis H3:** A-awareness buys stability. M1 should be unstable under tiny perturbations, while the physics-aware arms resist them.

**Protocol (transfer attack).** For each cell, 20 steps of white-box PGD on NAFNet find a perturbation $\eta$ with $\lVert\eta\rVert_2\le\epsilon\lVert y\rVert_2$ that maximises NAFNet's reconstruction error. ADMM-EPLL (tuned λ) then restores the *same* perturbed observation $y+\eta$. Setup: the first 10 test images, every kernel of each set, $\sigma\in\{1,5,15,25\}/255$ and $\epsilon\in\{0.5,1,2\}\%$, giving 3,240 attacked cells. Script: `scripts/stability_test.py`.

### Table 10 — PSNR drop (dB) under the NAFNet-optimised perturbation

“Clean” is the unperturbed PSNR on the same cells. The last column is the share of cells (image × PSF × ε) where ADMM-EPLL loses less than NAFNet.

| Set | σ | NAFNet clean | EPLL clean | NAFNet drop ε=0.5% | ε=1% | ε=2% | EPLL drop ε=0.5% | ε=1% | ε=2% | EPLL drops less (cells) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| $P_1$ | 1 | 30.89 | 31.78 | 9.84 | 13.08 | 16.31 | 5.59 | 10.13 | 15.03 | 92% |
| $P_1$ | 5 | 27.99 | 27.81 | 4.11 | 8.55 | 12.48 | 1.34 | 2.82 | 5.89 | 99% |
| $P_1$ | 15 | 25.92 | 25.57 | 1.36 | 3.46 | 7.38 | 0.40 | 0.90 | 2.04 | 100% |
| $P_1$ | 25 | 24.98 | 24.59 | 0.85 | 2.23 | 5.19 | 0.21 | 0.42 | 0.98 | 100% |
| $P_2$-interp | 1 | 25.00 | 31.10 | 5.37 | 7.14 | 9.62 | 3.34 | 8.27 | 14.33 | 38% |
| $P_2$-interp | 5 | 24.94 | 27.46 | 2.99 | 5.63 | 8.83 | 0.42 | 1.27 | 3.25 | 99% |
| $P_2$-interp | 15 | 24.69 | 25.36 | 1.57 | 3.30 | 6.21 | 0.09 | 0.28 | 1.03 | 100% |
| $P_2$-interp | 25 | 24.28 | 24.44 | 0.94 | 2.15 | 4.74 | 0.10 | 0.19 | 0.50 | 100% |
| $P_2$-extrap | 1 | 23.17 | 28.73 | 4.83 | 7.25 | 9.50 | 3.35 | 8.08 | 13.21 | 41% |
| $P_2$-extrap | 5 | 23.93 | 25.59 | 3.03 | 5.27 | 8.16 | 0.24 | 1.30 | 3.42 | 100% |
| $P_2$-extrap | 15 | 23.69 | 24.11 | 1.26 | 2.81 | 5.58 | 0.08 | 0.17 | 0.72 | 100% |
| $P_2$-extrap | 25 | 23.37 | 23.51 | 0.78 | 1.78 | 4.12 | 0.10 | 0.18 | 0.38 | 100% |

Perturbation size (mean RMS, /255 units): ε=0.5% → 0.64, ε=1% → 1.27, ε=2% → 2.51.

- **At σ ≥ 5/255, H3 holds clearly.** ADMM-EPLL loses 2–17 times less PSNR than NAFNet under the same perturbation (e.g. 0.28 vs. 3.30 dB on $P_2$-interp at σ = 15, ε = 1%), and loses less in 99–100% of cells.
- **At σ = 1/255 the picture splits by set.** On $P_1$, EPLL still loses less in **92%** of cells (5.59 vs. 9.84 dB at ε = 0.5%), so H3 holds in distribution. On $P_2$, it loses less in only **38–41%**; at ε = 2% it loses 14.3 vs. 9.6 dB on $P_2$-interp, i.e. EPLL is *more* affected. The smallest perturbation (0.64/255 RMS) is comparable to the noise, and the weak σ=1 λ (tuned for clean data) amplifies it; this is the same mechanism as the σ = 0 inverse crime (Section 9).
- **In absolute terms ADMM-EPLL stays ahead everywhere.** Its PSNR after the attack is higher than NAFNet's after the attack in every row, by 0.25 to 8.1 dB.
- **Caveat.** This is a transfer attack: η is NAFNet's worst case, not ADMM-EPLL's. Phase 2 added a white-box check (2C-7). A small white-box check attacks M2 through a reduced-iteration copy of its own solver (same 10 images, 6 $P_1$ kernels, σ = 5 and 15, ε = 1%): ADMM-EPLL then drops 4.39 / 1.29 dB and FISTA-TV 2.29 / 1.05 dB, against 8.55 / 3.46 dB for NAFNet under its own attack. M2 stays more stable, but by about 2–4×, not up to 17×. The result shows that NAFNet's adversarial directions do not carry over to the physics-aware solver; it is not a worst-case bound for M2.

**Verdict:** H3 is supported at $\sigma\ge5/255$. At $\sigma=1/255$ it is supported in distribution (92% of cells) but not under kernel mismatch (38–41%). The result is a transfer attack, not a per-method worst-case bound.

**With M3 (Phase 2).** A rerun of the same attack also fed the perturbed observation to USRNet (same 10 images, ε = 1%). On $P_2$-interp at σ = 5/15/25 the drops are NAFNet 5.01 / 2.65 / 1.80 dB, USRNet 2.95 / 1.11 / 0.72 dB and ADMM-EPLL 2.11 / 0.56 / 0.37 dB (this rerun's numbers differ slightly from Table 10). USRNet sits between the two arms, so physics-awareness gives most of the stability and the shallow GMM prior adds some of its own. At σ = 1/255 USRNet is the most stable of the three (7.08 vs. 8.76 for EPLL and 9.06 dB for NAFNet).

---

## 8. Perceptual quality (LPIPS)

LPIPS (lower is better) on the seeded 50-image test subset used for the $K$-sweep, $\sigma>0$, every kernel of each set. Best per row in bold.

### Table 11 — Mean LPIPS

<!-- lpips:start -->
| Set | σ | Wiener | R–L | FISTA-TV | ADMM-EPLL | U-Net | NAFNet |
|---|---:|---:|---:|---:|---:|---:|---:|
| $P_1$ | 1 | 0.396 | 0.266 | 0.115 | 0.109 | 0.117 | **0.094** |
| $P_1$ | 5 | 0.560 | 0.450 | 0.249 | 0.267 | 0.221 | **0.208** |
| $P_1$ | 15 | 0.601 | 0.735 | 0.348 | 0.399 | 0.323 | **0.315** |
| $P_1$ | 25 | 0.633 | 0.873 | 0.394 | 0.467 | 0.370 | **0.367** |
| $P_2$-interp | 1 | 0.439 | 0.285 | 0.122 | **0.116** | 0.280 | 0.305 |
| $P_2$-interp | 5 | 0.555 | 0.447 | **0.252** | 0.282 | 0.330 | 0.346 |
| $P_2$-interp | 15 | 0.589 | 0.696 | **0.352** | 0.414 | 0.382 | 0.396 |
| $P_2$-interp | 25 | 0.619 | 0.833 | **0.399** | 0.480 | 0.409 | 0.425 |
| $P_2$-extrap | 1 | 0.551 | 0.452 | **0.215** | 0.215 | 0.430 | 0.429 |
| $P_2$-extrap | 5 | 0.571 | 0.483 | **0.342** | 0.425 | 0.480 | 0.510 |
| $P_2$-extrap | 15 | 0.593 | 0.585 | **0.424** | 0.549 | 0.500 | 0.544 |
| $P_2$-extrap | 25 | 0.617 | 0.647 | **0.477** | 0.600 | 0.507 | 0.544 |
| $P_1$ | **mean σ>0** | 0.547 | 0.581 | 0.276 | 0.310 | 0.258 | **0.246** |
| $P_2$-interp | **mean σ>0** | 0.551 | 0.565 | **0.281** | 0.323 | 0.350 | 0.368 |
| $P_2$-extrap | **mean σ>0** | 0.583 | 0.542 | **0.364** | 0.447 | 0.479 | 0.507 |
<!-- lpips:end -->

- **In distribution, the networks are perceptually better than PSNR suggests.** On $P_1$, ADMM-EPLL and NAFNet are tied in PSNR, but NAFNet's LPIPS is 0.246 against 0.310. NAFNet is best at every noise level on $P_1$.
- **Under mismatch, the physics-aware solvers win perceptually, and FISTA-TV is best.** FISTA-TV has the lowest LPIPS in every $P_2$ row except $P_2$-interp at σ = 1, where ADMM-EPLL is ahead by 0.006 (on $P_2$-extrap at σ = 1 the two tie at 0.215). Averaged over σ > 0, FISTA-TV scores 0.281 on $P_2$-interp and 0.364 on $P_2$-extrap, against 0.368 and 0.507 for NAFNet.
- **PSNR and LPIPS rank the two M2 solvers differently.** ADMM-EPLL beats FISTA-TV by 0.4–1.2 dB in PSNR in every row of Table 1, but FISTA-TV has the better LPIPS at every σ ≥ 5/255, on $P_1$ as well. A likely reason: the EPLL estimate averages many overlapping patch reconstructions, which lowers the squared error but smooths fine detail, while TV keeps sharp edges, which LPIPS rewards. The gap is largest at high noise (e.g. 0.477 vs. 0.600 on $P_2$-extrap at σ = 25).
- **U-Net is perceptually slightly better than NAFNet under mismatch** (0.350 vs. 0.368 on $P_2$-interp), although NAFNet is better on $P_1$.
- **With M3 (Phase 2).** USRNet's LPIPS is 0.257 / 0.272 / 0.403 on $P_1$ / $P_2$-interp / $P_2$-extrap: close to NAFNet in distribution, the best of all methods on $P_2$-interp, and second to FISTA-TV on $P_2$-extrap. ISTA-Net (0.341 / 0.347 / 0.499) and LISTA (0.493 / 0.492 / 0.610) are worse.

---

## 9. The noiseless case is an inverse crime

At $\sigma=0$ the test observations are produced with exactly the circular FFT operator that the M2 solvers invert, with no noise and no quantization. Wiener deconvolution then inverts the blur almost exactly, scoring 80–100 dB, and the other M2 solvers are inflated as well. Such numbers say nothing about real deblurring.

As a check we rounded the $\sigma=0$ observations to 8-bit levels, an error of about 0.0011 RMS. Wiener collapses to 5–13 dB, far below the blurred input, because it amplifies the quantization error without limit. ADMM-EPLL, whose $\sigma=0$ weight was tuned to almost no regularisation, loses 6–9 dB. The networks and Richardson–Lucy are essentially unaffected. Even on quantized data, though, ADMM-EPLL and FISTA-TV stay well ahead of NAFNet on $P_2$ (e.g. 32.0 and 32.5 vs. 24.8 dB on $P_2$-interp).

We therefore exclude $\sigma=0$ from every average in this report and do not use it for any M1-vs-M2 claim. In future, observations should be quantized, or a noise floor added, as part of the protocol.

### Table 12 — σ = 0: exact observations vs. 8-bit quantized

Test PSNR (dB). The λ values tuned for $\sigma=0$ are kept.

| Method | $P_1$ exact | $P_1$ 8-bit | $P_2$-interp exact | $P_2$-interp 8-bit | $P_2$-extrap exact | $P_2$-extrap 8-bit |
|---|---:|---:|---:|---:|---:|---:|
| Blurred input | 24.55 | 24.55 | 24.11 | 24.11 | 22.59 | 22.59 |
| Wiener | 100.49 | 12.59 | 82.70 | 6.66 | 80.31 | 5.41 |
| Richardson–Lucy | 28.44 | 28.38 | 27.43 | 27.41 | 24.78 | 24.78 |
| FISTA-TV | 34.22 | 33.52 | 33.03 | 32.51 | 29.96 | 29.62 |
| ADMM-EPLL | 41.00 | 33.58 | 38.89 | 32.04 | 36.09 | 27.30 |
| U-Net | 30.29 | 30.17 | 25.05 | 25.01 | 22.70 | 22.73 |
| NAFNet | 32.61 | 32.09 | 24.90 | 24.79 | 22.72 | 22.71 |

---

## 10. Discussion

1. **In distribution, a 17 M-parameter network and a 200-component GMM with five tuned scalars are on par.** NAFNet’s advantage on $P_1$ is at most 0.5 dB and appears only at moderate-to-high noise. The learned prior (EPLL) is worth about 0.7 dB over the hand-crafted one (TV).
2. **Physics-awareness is what transfers.** Under kernel mismatch the M1 networks lose half their gain, and on unseen motion directions nearly all of it, while the M2 solvers barely degrade. The per-σ oracle and the residual analysis both point to the unknown kernel, not the unknown noise level, as the cause.
3. **Architecture matters only in distribution.** NAFNet beats U-Net by 0.7 dB on $P_1$ and by less than 0.1 dB on $P_2$.
4. **The gap closes with noise.** At $\sigma=25/255$ all good methods lie within about 1 dB on every set: the problem is noise-limited, and knowing the kernel helps less.
5. **The metric changes the ranking, but not the mismatch conclusion.** Perceptually (LPIPS) the networks win clearly on the training kernels, where PSNR calls a tie. Under kernel mismatch the physics-aware solvers win by both metrics: ADMM-EPLL by PSNR, FISTA-TV by LPIPS.
6. **Physics-awareness buys stability when the noise model leaves room for it.** At σ ≥ 5/255, NAFNet's adversarial perturbations barely affect ADMM-EPLL; at σ = 1/255 the weakly regularised solver amplifies them under mismatch, although it remains more stable in distribution.

### Hypothesis scorecard (M1 vs. M2, and with M3 from Phase 2)

| Hypothesis | Prediction | Result (M1 vs. M2) | With M3 (USRNet) |
|---|---|---|---|
| **H1** — physics-awareness pays off as information degrades | Gap widens with kernel mismatch | **Supported**: EPLL goes from tied to +2–6 dB (Sections 2, 4) | **Supported**: keeps its gain (+5.60 → +5.51 / +4.83 dB) |
| | Gap widens with noise | **Not supported**: EPLL's advantage shrinks as noise grows (Table 1) | **Not supported**: lead over NAFNet on $P_1$ shrinks from +0.91 (σ = 1) to −0.08 dB (σ = 25) |
| | Gap widens with texture | **Not supported / reverses**: NAFNet's lead goes from +0.15 dB on low-texture images to −0.04 dB on high-texture images; EPLL is relatively better on textured images (Section 6) | **Weak**: lead over NAFNet +0.13 → +0.32 dB from low to high texture, in distribution only |
| **H2** — prior depth matters most on texture | Deep prior wins on texture | **Not supported**: NAFNet's lead comes from smooth images (Section 6) | **Not supported**: deep prior beats EPLL by ~0.27 dB at every texture level (ρ = −0.04) |
| **H3** — A-awareness buys stability | M2 resists perturbations that break M1 | **Supported at σ ≥ 5/255** (2–17× smaller drop; 99–100% of cells). At σ = 1/255: in-distribution yes (92% of cells), mismatch no (38–41%). Transfer attack only (Section 7) | **Partly**: drop between NAFNet and EPLL at σ ≥ 5 (2.95 vs. 5.01 / 2.11 dB at σ = 5); most stable at σ = 1 |

### Fairness and limitations

- **M2 is given the true $k$ and $\sigma$** (non-blind), and its $\lambda$ is tuned per noise level on val. This is the intended contrast between the arms, not a confound. A blind or estimated-kernel M2 is not evaluated.
- **M3 (unrolled, physics-aware networks) was trained in Phase 2**, after this comparison; its results on the same cells are added where noted (Tables 4, the texture, H3 and LPIPS sections, the scorecard). The full M3 analysis is in the final report.
- **H3 is a transfer attack** on 10 test images. A small white-box check attacks M2 through a reduced-iteration copy of its own solver (same 10 images, 6 $P_1$ kernels, σ = 5 and 15, ε = 1%): ADMM-EPLL then drops 4.39 / 1.29 dB and FISTA-TV 2.29 / 1.05 dB, against 8.55 / 3.46 dB for NAFNet under its own attack. M2 stays more stable, but by about 2–4×, not up to 17×.
- The noise model is synthetic Gaussian with circular boundaries; real blur (GoPro) is not evaluated.
- Each model was trained once (one seed); differences of a few tenths of a dB between M1 variants should be read with that in mind.
- LPIPS is reported on a 50-image test subset, not the full test split.
- The texture analysis (H2) uses a single texture measure (mean gradient magnitude).
- The K-sweep reuses the λ tuned for $K=200$ and runs on 50 images. For ADMM-EPLL at $\sigma=0$, the best λ lay at the edge of the search grid (an inverse-crime effect, Section 9).

---

## 11. Reproducibility and status

### Code and data

| Item | Location |
|---|---|
| M1 training | `scripts/train_m1.py` |
| M1 evaluation | `scripts/eval_m1.py`, `scripts/evaluate.py` |
| EPLL/GMM prior | `scripts/train_gmm.py` |
| M3 training (USRNet / ISTA-Net / LISTA) | `scripts/train_m3.py`, `src/deblur/methods/unrolled/` |
| Unified evaluation | `scripts/evaluate.py` (M2 GPU backend: `--m2-backend torch`) |
| H3 stability (transfer attack) | `scripts/stability_test.py`, `src/deblur/metrics/stability.py` |
| Tables and statistics | `scripts/analyze_m1_m2.py` |
| Texture analysis (H2) | `scripts/analyze_texture.py` → `report/generated/texture.md` |
| H3 and LPIPS tables | `scripts/analyze_h3_lpips.py` → `report/generated/h3.md`, `lpips.md` |
| Qualitative figure | `scripts/make_qualitative.py` |
| Aggregated results | `report/generated/numbers.json`, `psnr_P1.dat`, `psnr_P2_interp.dat`, `psnr_P2_extrap.dat`, `ksweep.dat` |
| Qualitative crops | `report/generated/qualitative/` |
| Figures | `report/generated/figure1_psnr_vs_sigma.png`, `report/generated/figure3_ksweep.png` |

The H3 run used, once per PSF set (`P1`, `P2_interp`, `P2_extrap`):

```bash
# repeat for P2_interp / P2_extrap, changing --psf-set and --out
python3 scripts/stability_test.py --data-root data \
  --m1-checkpoint checkpoints/m1/nafnet/best.pt \
  --gmm checkpoints/m2/gmm_K200.npz \
  --lambda-values 0,3.54e-6,8.84e-5,7.96e-4,2.21e-3 \
  --psf-set P1 --psf-limit 100 --sigmas 1,5,15,25 \
  --eps 0.005,0.01,0.02 --limit 10 \
  --out artifacts/stability/h3_P1.csv
```

The five λ values are the unused σ=0 slot followed by the DPIR rule
$0.23\sigma^2$ for σ = 1, 5, 15, 25; if the tuned values in your run differ,
substitute them. The analysis script expects
`artifacts/stability/h3_<set>.csv`.

LPIPS used, for every method:

```bash
python3 scripts/evaluate.py --arm m1 --data-root data \
  --checkpoint checkpoints/m1/nafnet/best.pt \
  --subset 50 --sigmas 1,5,15,25 --lpips \
  --out artifacts/eval/lpips/nafnet.csv
```

For M2 use `--arm m2 --method ... --gmm ...`; for M3 use `--arm m3
--checkpoint ...`. The analysis script expects
`artifacts/eval/lpips/<method>.csv`.

Protocol manifests (PSF sets, splits, validation subset) are git-ignored; regenerate them with:

```bash
python3 scripts/setup_datasets.py --datasets bsds500 --write-protocol
```

The raw per-cell evaluation CSVs and the `sigma0_quantized` CSVs used by `scripts/analyze_m1_m2.py` are not included in this snapshot; rerun `scripts/evaluate.py` (and the 8-bit σ=0 pass) to regenerate them.

### Status

- **M1 + M2:** complete comparison, reported above.
- **M3:** trained and evaluated in Phase 2 (see below); added to Table 4, the texture, H3 and LPIPS sections and the scorecard.
- **H2:** texture analysis done (Section 6); not supported.
- **H3:** transfer attack run on all three PSF sets (Section 7); supported at σ ≥ 5/255. At σ = 1/255 it holds in distribution (92% of cells) but not under kernel mismatch (38–41%). With M3, USRNet sits between NAFNet and EPLL: physics gives most of the stability (Section 7).
- **LPIPS:** all methods on the 50-image test subset (Section 8).
- **σ=0:** excluded from headline averages; 8-bit check reported. Future runs should quantize observations or add a noise floor to the protocol.
- **Overfitting check (after the mid-evaluation):** NAFNet scored on 20 training vs 20 test images under identical conditions shows no memorisation (gap −0.04 dB vs −0.08 dB for the EPLL control); `scripts/analyze_overfit.py`, `report/nafnet_overfitting.pdf`.
- **Phase 2 (done):** real-data learning curve, M3 training, protocol v2, the 2C-5 coverage ablation and real-blur benchmarks; summary below. Run record: `vault/Phase 2 Run Checklist.md`.
- **Phase 3 (done):** kernel-placement ladder, kernel-swap probe, spectral-loss and linear-filter analyses, 2×2 mismatch-aware training; summary in Section 12, predictions and outcomes in `vault/Phase 3 Pre-registration.md`.
- **Final results:** `report/final_report.pdf` and `report/final_presentation.pptx`.

### Mid-evaluation feedback

The reviewer suggested that (1) M1 may be data-hungry or overfit, and (2) three kernel families are too few. The overfitting part is answered above. Both are addressed by Phase 2, specified in `vault/Proposed Approach.md` §12. All results in this report are **protocol v1** and stay frozen as the mid-evaluation reference.

### What Phase 2 did and found

The plan written at the mid-evaluation is in `vault/Proposed Approach.md` §12. In short, what was run and what it showed (PSNR is the mean over σ > 0; full tables in `report/final_report.pdf`):

1. **M3 fixed, trained and evaluated** (USRNet padding and output; residual phases for ISTA-Net/LISTA). On v1, USRNet is +0.27 dB over ADMM-EPLL on $P_1$ and +0.27 / +0.24 dB on $P_2$ (Holm p < 10⁻³⁰); its $P_2$ drop is −0.43 dB, like ADMM-EPLL (−0.41) and unlike NAFNet (−2.76). ISTA-Net and LISTA are robust but weaker: light priors lose to the GMM. Physics-awareness, not prior depth, is what transfers.
2. **Data-hunger tested directly:** NAFNet trained on 50 / 100 / 200 real images spreads over 0.08 dB on $P_1$, and the $P_2$ drop is −2.91 dB at 50 images and −2.76 at 200. More data of the same kind does not help, so the synthetic-data gate was closed and `syn-v1` was not generated. A control adding 800 DIV2K images (5× the data, half of the batches) confirms it: +0.02 dB on $P_1$ and an unseen-kernel drop of −2.87 dB (−2.76 without).
3. **Protocol v2:** four training families (Gaussian, anisotropic Gaussian, motion, camera shake) and three unseen families (defocus disks, rings, ghosts), 60 test kernels × 5 noise levels × 200 test images, 8-bit quantized observations. On v2, USRNet (3 seeds) reaches 27.16 dB on $P_1$ and 27.57 dB on the unseen families; NAFNet (3 seeds) 21.97 dB on the unseen families.
4. **Real blur:** recorded Levin kernels on BSDS500 test images, Levin real captures (32) and the Sun et al. benchmark (640). On provided blurred inputs EPLL beats the standard USRNet (Sun 32.53 vs. 31.72 dB, Levin real 30.33 vs. 29.56 dB), which Phase 3 then addressed.
5. **White-box H3:** A small white-box check attacks M2 through a reduced-iteration copy of its own solver (same 10 images, 6 $P_1$ kernels, σ = 5 and 15, ε = 1%): ADMM-EPLL then drops 4.39 / 1.29 dB and FISTA-TV 2.29 / 1.05 dB, against 8.55 / 3.46 dB for NAFNet under its own attack. M2 stays more stable, but by about 2–4×, not up to 17×.
6. **M3 on the Phase 1 analyses:** added to Table 4, the texture, H3 and LPIPS sections and the scorecard above; the verdicts do not change.
7. **Still not done:** GoPro/blind deblurring, and official pretrained USRNet/DPIR weights as an external reference (see the final report's limitations).

---

## 12. From diagnosis to a proposed method (Phase 3)

### 12.0 What Phase 3 ran and found

Phase 3 was run on protocol v2 after Phase 2, with its predictions written down first (`vault/Phase 3 Pre-registration.md`, which also lists the outcome of each one). Instead of a single K-NAFNet it became a controlled **placement ladder**: one NAFNet backbone, data and training budget, with only the place where the kernel enters changed. PSNR on the unseen families ($P_2$-extrap, mean over σ > 0, mean ± std over 3 seeds):

| Variant | $P_2$-extrap (dB) | Δ vs. no kernel |
|---|---|---|
| No kernel (NAFNet) | 21.97 ± 0.18 | – |
| Kernel as input maps | 20.78 ± 0.01 | −1.19 |
| FiLM in every block | 17.23 ± 0.84 | −4.74 |
| One FFT data step, no FiLM | 25.05 ± 0.05 | +3.08 |
| FiLM + one FFT data step (K-NAFNet) | 23.45 ± 0.41 | +1.48 |
| 4-stage unrolled NAFNet | 27.14 ± 0.38 | +5.17 |
| USRNet (reference) | 27.57 ± 0.06 | +5.60 |

- **Conditioning hurts, a data step helps.** Input maps and FiLM are below no kernel on unseen families (Holm p < 10⁻³², 200 test images). K-NAFNet's pre-registered target (unseen-family drop < 0.5 dB) failed: its drop is 3.01 dB, and without FiLM the same data step drops only 0.96 dB. The unrolled net is 0.44 dB below USRNet (7/200 images), so the placement carries most of the gain, not all; on training families it is 0.14 dB above USRNet. Per-image bootstrap 95% intervals on the differences are narrow (e.g. data step +3.08 [+2.99, +3.17] dB, FiLM −4.74 [−4.86, −4.63] dB).
- **Second backbone (U-Net, one seed per variant).** Conditioning also hurts: on unseen families input maps −1.34 dB and FiLM −2.68 dB against the plain U-Net (21.62 dB). FiLM + data step beats FiLM by 2.38 dB but only returns to the no-kernel level (−0.31 dB, Holm p = 0.07).
- **Per family.** FiLM is worst on defocus (14.74 dB, 5.3 dB below the blurred input) and rings (17.84 dB). With a data step, FiLM and no-FiLM tie on ghosts (26.77 vs. 26.76 dB), but FiLM loses 2.7 dB on defocus and 2.1 dB on rings, the families whose spectra the blur destroys most. ADMM-EPLL, USRNet and the unrolled net are within about 1 dB of each other on every family.
- **Kernel-swap probe.** Told a wrong kernel, the FiLM net scores higher than with the true one (20.43 dB with the nearest training kernel vs. 18.20 with the true kernel): it uses the kernel as a lookup key. Through a data step the true kernel is worth +3 to +7 dB, like Wiener. Repeated on 100 images, these values move by at most 0.08 dB.
- **Spectral loss.** The gain from the kernel tracks how much of the spectrum the blur destroys (Spearman ρ −0.92 to −0.99 over 12 unseen kernels; caveat: spectral loss also grows with kernel size).
- **Linear-filter test.** One filter shared by all kernels explains R² 0.13 of what NAFNet adds, a per-kernel filter 0.77 (0.12 / 0.74 on 50 images): NAFNet adapts to the kernel, so the "one fixed filter" explanation failed.
- **Real captures (2×2 mismatch-aware training, one seed each).** Training USRNet with realistic boundaries (linear blur + edge taper) in half of the batches fixes Levin's two largest kernels (22.52 → 31.99 dB; Levin real 29.56 → 33.00 dB, 31/32 images) at no grid cost (+0.07 dB). Stopped at the same 66k iterations as the other mismatch runs it still reaches 32.10 dB, so the gain is not extra training. Kernel noise alone gives a smaller gain (Levin real 32.00 dB) and costs about 0.1 dB on the grid; both together give the best Levin real score, 33.70 dB (ADMM-EPLL 30.33, FISTA-TV 31.91). On Sun every variant gains about 1 dB over standard USRNet (31.72) and reaches EPLL (32.53; boundaries 32.65). The gain is the same with circular blur, and on circular Sun standard USRNet still trails EPLL (31.78 vs. 32.55 dB), so the Sun gap was not about boundaries (Sun is itself synthetic).
- **K-NAFNet with mismatch training** (boundaries + kernel noise): +0.68 dB on unseen grid families and +0.99 dB on Levin real (32.24 dB), but still 0.76 dB below boundary-trained USRNet on Levin and 4.55 dB below EPLL on Sun.

The full results, statistics and limitations are in `report/final_report.pdf` and `report/final_presentation.pptx`. Sections 12.1–12.4 below are the **original proposal as written at the mid-evaluation**, kept for the record; the experiments actually run are those above.

### Original proposal (mid-evaluation)

The comparison is designed to end in a diagnosis, not just a leaderboard:

- **M1** has the deepest prior but is kernel-blind. It is tied with EPLL in distribution and loses half its gain on unseen motion angles; on unseen families it is barely above the blurred input.
- **M2** has the right physics but a shallow prior. Its mismatch robustness is real, but the GMM saturates as $K$ grows, the learned-prior margin over TV narrows on texture, and the TV variant carries the staircase/ringing risk.
- **M3** is the designed synthesis, but it pays for unrolling and was still untrained at the mid-evaluation.

The proposed follow-up is **K-NAFNet**: keep M1's backbone, give it the one thing it lacks — the known kernel and noise level — and add one explicit data-consistency step so the output cannot drift from the observation. It is not a fourth arm in the controlled comparison; it is the method the comparison motivates, and it is evaluated separately against all three arms.

### 12.1 Architecture

| Component | Design | Parameters |
|---|---|---:|
| Backbone | NAFNet width 32, `enc_blocks=(1,1,1,28)`, 36 NAFBlocks | 17.1 M |
| Kernel encoder | $31\times31$ kernel → 3×3 conv (16) → GELU → 3×3 conv (32) → global average pool → linear (64) | ≈0.02 M |
| Noise encoder | Fourier features of $\log\sigma$ → two-layer MLP (16) | <0.01 M |
| Conditioning | FiLM in every NAFBlock, shared per scale: $h\leftarrow h+(1+\gamma_s(c))B_\ell(h)+\beta_s(c)$, with $c=[e_k;e_\sigma]$ and $\gamma_s,\beta_s$ initialised to zero | ≈0.08 M |
| Output | $\hat{x}_0=y+f_\theta(y,c)$ | — |
| Data consistency | one closed-form FFT step $\hat{X}=(\overline{K}Y+\rho\hat{X}_0)/(\lvert K\rvert^2+\rho)$ | 0 |
| **Total** | | **≈17.2 M** |

The backbone is identical to M1, so the comparison tests *conditioning and data consistency*, not capacity. The kernel encoder is global because the PSF is spatially uniform; FiLM is used instead of concatenating a kernel map so the conditioning is cheap and acts at every scale. Initialising the FiLM scales to zero means training starts as an unconditional NAFNet.

The data-consistency step is the $x$-update of HQS/ADMM, applied once:

$$
\hat{x}=\arg\min_x \tfrac12\lVert Ax-y\rVert_2^2+\frac{\rho}{2}\lVert x-\hat{x}_0\rVert_2^2
\quad\Longleftrightarrow\quad
\hat{X}=\frac{\overline{K}Y+\rho\hat{X}_0}{|K|^2+\rho}.
$$

$\rho\to\infty$ returns the raw network output; $\rho\to0$ returns the unstable inverse filter. $\rho$ is selected on validation as a function of σ. A 2–4-step unrolled version is an ablation.

### 12.2 Training

| Item | Setting |
|---|---|
| Data | Protocol v2 $P_1$ pool (families 1–4), same real images as M1-v2, plus `syn-v1` only if Phase 2A adopts it |
| Conditions | One model over all kernels and $\sigma>0$; no per-kernel or per-σ checkpoints |
| Patches | 128×128 random crops, rot90 + flip, kernel and σ drawn per patch, as M1 |
| Kernel jitter | With probability 0.1, perturb angle ±7.5°, length ±2 px or width ±0.3 px, so the encoder sees a continuous manifold |
| Loss | L2 on the final $\hat{x}$ after DC, plus $0.1\times$L2 on $\hat{x}_0$ |
| Optimiser | AdamW, lr $2\times10^{-4}$, wd $10^{-4}$, 1k warm-up + cosine, grad clip 1.0 |
| Budget | 100k iterations, batch 16, ≈3–5 GPU-h on the RTX 3090 Ti |
| Init / selection | From scratch on the v2 data; same 10-image val subset and 60-cell $P_1$ grid as M1 |

Kernel jitter and the wrong-kernel test are the safeguards against the failure this study already measured: a network that ignores the condition and memorises the training pool.

### 12.3 Evaluation and falsification

The headline table has four rows — **M1-v2, M2, M3-v2, K-NAFNet** — on $P_1$, $P_2$-interp, $P_2$-extrap and real kernels, using the same metrics and paired Wilcoxon tests as Phase 1. The ablations are:

| ID | Variant | Question |
|---|---|---|
| A0 | M1-v2 (no $k$) | Baseline: deep prior without physics |
| A1 | $k$ as a second input channel | Is simple concatenation enough? |
| A2 | Kernel encoder + FiLM | Does global conditioning work? |
| A3 | A2 + σ embedding | Does σ conditioning add anything? |
| A4 | A3 + one DC step | **Primary:** does explicit consistency help? |
| A5 | A4 + 2–4 unrolled DC steps | Is iteration worth the cost? |
| A6 | A4 without kernel jitter | Does jitter prevent pool memorisation? |
| A7 | A4 with the wrong kernel at test | Is the condition used? |
| A8 | A4 with $e_k=0$ at test | How much comes from conditioning? |

| ID | Claim | Target | Falsified if |
|---|---|---|---|
| **P1** | Conditioning costs nothing in distribution | Within 0.2 dB of M1-v2 on v2 $P_1$ | Loses >0.3 dB |
| **P2** | Conditioning closes the unseen-parameter gap | ≥2 dB above M1 and within 1 dB of M2 on $P_2$-interp | Still >2 dB behind M2 |
| **P3** | Conditioning transfers to unseen families | Beats M1 on $P_2$-extrap | No gain over M1 |
| **P4** | One DC step buys stability | Smaller H3 drop than M1, approaching M2 | H3 drop unchanged |
| **P5** | The deep prior fixes M2's texture deficit without hallucination | Positive K-NAFNet−EPLL on high-texture images | Inherits M1's texture behaviour |
| **P6** | The condition is actually used | Wrong kernel hurts more than the true kernel; zeroing $e_k$ hurts $P_2$ but not $P_1$ | No difference |

P3 is the honest stress test: a kernel encoder sees shape, not a family label, so it may transfer to defocus, ring and ghost kernels; if it does not, unseen families need explicit iteration (M3) or a broader prior, and that is a negative result worth reporting.

### 12.4 Decision gate and budget

Phase 3 starts after the 2C-5 coverage ablation:

- If **2C-5** (v2-trained NAFNet on the frozen v1 $P_2$ sets) already closes the gap, kernel **coverage** is sufficient; K-NAFNet's remaining contribution is the DC step, σ conditioning and cheaper inference. Report both and recommend the cheaper option.
- If **2C-5** does not close the gap, K-NAFNet is the main proposal.
- If **K-NAFNet also fails on $P_2$-extrap**, the conclusion is that unseen families require explicit iterative physics, not just conditioning.

Budget is ≈8–12 GPU-h: 3–5 h for the primary training, 2–3 h for the ablations, 3–4 h for evaluation, over one to ten days. One seed for the headline; a second seed only if the $P_2$ gain is below 0.5 dB. Full specification: `vault/Proposed Approach.md` §12.9.

**Positioning.** This is not a claim of a new architecture family. SRMD conditions on a degradation map, USRNet unrolls HQS with a CNN prior, IRCNN/DPIR use a CNN denoiser inside a plug-and-play solver, and NAFNet is a strong modern prior. K-NAFNet is the controlled synthesis the comparison points to: a modern deep prior, an explicit kernel condition, and one data-consistency step, evaluated under the same protocol as the arms. Its value is the ablation — which ingredient buys mismatch robustness — not state-of-the-art PSNR.

---

## Glossary

| Term | Meaning |
|---|---|
| **PSF / kernel $k$** | Point-spread function: the blur pattern convolved with the sharp image. |
| **$P_1$ / $P_2$** | Training kernels / mismatch kernels. $P_2$-interp uses unseen parameters of seen families; $P_2$-extrap uses an unseen family (defocus). |
| **$\sigma$** | Noise standard deviation, expressed in `/255` units. |
| **PSNR** | Peak signal-to-noise ratio, dB; higher is better. |
| **SSIM** | Structural similarity, 0–1; higher is better. |
| **LPIPS** | Learned perceptual image patch similarity; lower is better. |
| **Data consistency** | $\mathrm{RMSE}(k * \hat{x} - y)$; how well the restoration explains the observation. |
| **EPLL / GMM** | Expected Patch Log Likelihood: a Gaussian-mixture prior over image patches. |
| **TV / FISTA / ADMM** | Total variation prior; accelerated proximal gradient; alternating direction method of multipliers. |
| **HQS** | Half-quadratic splitting; the optimization template behind USRNet. |
| **PGD** | Projected gradient descent/ascent; here used to find the worst small perturbation. |
| **Transfer attack** | A perturbation optimized against one model (here M1) and applied to another (here M2). |
| **In distribution / mismatch** | Test kernels drawn from $P_1$ / from $P_2$. |
| **Interpolation / extrapolation** | Unseen parameters within a seen family / an unseen kernel family. |
| **Inverse crime** | Evaluating on data generated with exactly the same operator and no noise/quantization, which makes inversion artificially easy. |
| **$K$-sweep** | Varying the number of GMM components in EPLL to probe prior capacity. |
| **Per-σ oracle** | A model specialized to one noise level; it measures how much knowing σ would help. |
| **Val / test** | BSDS500 validation (selection) and test (reporting) splits; test is never used for tuning. |

---

*Data: `report/generated/numbers.json` · Report source: this Markdown file.*
