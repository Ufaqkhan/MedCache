<h1 align="center">
  <img src="assets/logo.png" width="48" style="vertical-align: middle;" alt="MedCache logo"> MedCache: Training-Free Spatially Aware Caching for Accelerated Medical Video Generation
</h1>

<p align="center">
  <a href="https://neurips.cc/"><img src="https://img.shields.io/badge/NeurIPS-2026-1f6feb.svg" alt="NeurIPS 2026"></a>
  <a href="https://openreview.net/forum?id=nJdSfl9uaK"><img src="https://img.shields.io/badge/Paper-OpenReview-8c1b13.svg" alt="Paper"></a>
  <a href="https://ufaqkhan.github.io/MedCache-Website/"><img src="https://img.shields.io/badge/Project-Website-0f766e.svg" alt="Project website"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-green.svg" alt="License"></a>
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white" alt="PyTorch">
</p>

<p align="center">
  <b>Ufaq Khan<sup>1*</sup>, Umair Nawaz<sup>1</sup>, Sathira Silva<sup>1</sup>, Numan Saeed<sup>1</sup>, Muhammad Umer Sheikh<sup>1</sup>,<br>
  Muhammad Bilal<sup>3</sup>, Junaid Qadir<sup>4</sup>, Lena Maier-Hein<sup>1,2</sup>, Yutong Xie<sup>1</sup>, Muhammad Haris Khan<sup>1</sup></b>
</p>
<p align="center">
  <sup>1</sup>Mohamed bin Zayed University of Artificial Intelligence &nbsp; <sup>2</sup>DKFZ Heidelberg, Helmholtz Imaging &nbsp;
  <sup>3</sup>Birmingham City University &nbsp; <sup>4</sup>Qatar University<br>
  <sup>*</sup>Corresponding author
</p>

<p align="center">
  <b>MedCache</b> is a training-free, probe-free cache for rectified-flow video generation. It reads a spatial
  risk map directly from the latent and uses it to decide when a denoising pass can reuse its cached result,
  giving <b>2.3–3.8×</b> wall-clock speedups on Cosmos-H-Surgical, Cosmos-Predict2.5 and WAN2.1.
</p>

<p align="center">
  <img src="assets/videos/baseline_vs_medcache.gif" width="900" alt="Uncached Cosmos-H-Surgical 2B versus MedCache on the same input">
</p>

---

## 📖 Abstract

Video world models are increasingly adapted to medical applications such as surgical simulation, procedural
rehearsal, and synthetic data generation, but their inference cost remains a major barrier to practical use.
Training-free caching can accelerate existing checkpoints without retraining, yet current methods trade decision
quality against decision cost. Lightweight caches reduce the latent change to a single global statistic that
weights every region equally, which is a poor fit for medical video, where clinically meaningful change is often
confined to a small region, such as a tool-tissue interaction. Probe-based caches recover spatial awareness by
partially running the network at every step, but this cost is paid whether or not the step is skipped, eroding the
speedup. Our key observation is that the spatial signal needed for selective reuse is already present in the
latent. We introduce **MedCache**, a training-free and probe-free cache for rectified-flow video generation.
MedCache computes a spatial risk map directly from the latent with inexpensive arithmetic and uses it to weight the
accumulated drift so that changes in high-risk regions count more toward the recompute decision. A prompt-derived
domain prior sets the operating point, and a lazy consistency guard runs only when reuse is no longer clearly safe.
Across three open world-model families (WAN2.1, Cosmos-Predict-2.5, and Cosmos-H-Surgical) and a HunyuanVideo
transfer evaluation, MedCache accelerates every model tested and gives the strongest speed-quality trade-off in the
medical and image-conditioned settings that motivate its design. On Cosmos-H-Surgical 2B Text2World, it raises
Total quality from 0.767 to 0.837, achieving a 2.86× speedup over the uncached baseline. Ablations show that
risk-weighted drift is the main source of runtime gain, while the prompt prior and the lazy guard are optional
controls that tune the operating point.

---

## 🔬 Method

<p align="center">
  <img src="assets/figures/framework.png" width="950" alt="MedCache overview">
</p>

Sampling a video with classifier-free guidance runs the diffusion transformer twice per step, once with the
condition and once without. MedCache sits around these network passes. For each pass it either runs the network
or reuses the residual `output − input` that it cached at the last computed pass of the same branch. The
decision is taken on the conditional pass and the unconditional pass of the same step follows it.

* **Latent-derived spatial risk map (core).** From the current latent MedCache computes three cheap cues: a
  structural cue (Sobel gradient magnitude), a high-frequency cue (absolute Laplacian) and a relative-motion cue
  (change from the previous step's latent). Each cue is min-max normalized and the weighted sum
  (α<sub>S</sub>, α<sub>F</sub>, α<sub>M</sub>) = (1.00, 0.75, 1.25) is normalized again into the risk map *r*.
  The map is refreshed whenever the network runs and kept while passes are reused.
* **Risk-weighted accumulated drift (core).** The per-location input change *d* = mean<sub>C,T</sub>|x<sub>n</sub> − x<sub>n−2</sub>|
  is weighted by (1 + β*r*), so change in risky regions counts more. Scaled by the network's recent
  output/input sensitivity *k* and the last computed output, it is added to the accumulated error *Ê*.
* **Decision.** *Ê* ≥ κτ<sub>eff</sub>: run the network and reset *Ê*. η τ<sub>eff</sub> < *Ê* < κτ<sub>eff</sub>: run the
  lazy guard, then reuse unless it vetoes. *Ê* ≤ η τ<sub>eff</sub>: reuse. A reuse accepted with *Ê* ≥ τ<sub>eff</sub>
  resets *Ê*. The first `warmup_steps` and last `final_steps` steps always run the network.
* **Optional prompt prior.** Keywords in the prompt select a domain scale σ and τ<sub>eff</sub> = στ: intervention
  0.70, diagnostic imaging 0.85, clinical exam 0.95, rehabilitation 1.00, animation/education 1.25. Prompts without
  a keyword keep σ = 1.
* **Optional lazy guard.** On the 12% highest-risk locations it compares the Laplacian energy of the candidate
  reused output with that of the last computed output and forces a recompute when the ratio exceeds ρ = 1.5.

All of this is a few small convolutions and reductions on the latent, so the decision costs a negligible fraction
of a network pass. There is nothing to train and the network is not modified.

---

## 📁 Repository layout

```
MedCache/
├── medcache/                   # the method: a small, model-agnostic PyTorch package
│   ├── cache.py                #   MedCache controller (reuse-or-compute decision per network pass)
│   ├── risk.py                 #   latent-derived spatial risk map and guard helpers
│   ├── prior.py                #   optional prompt-derived domain prior
│   ├── config.py               #   MedCacheConfig (paper defaults)
│   ├── hooks.py                #   attach()/detach(): wrap any denoiser's forward
│   └── cli.py                  #   --medcache_* flags for argparse scripts
├── Models/                     # upstream model code with MedCache integrated
│   ├── Cosmos-H-Surgical/      #   NVIDIA-Medtech/Cosmos-H-Surgical (predict) @ b01c574
│   ├── Cosmos-Predict2.5/      #   nvidia-cosmos/cosmos-predict2.5 @ 18d7de5
│   └── WAN2.1/                 #   Wan-Video/Wan2.1 @ 9737cba
├── Evaluation/                 # Med-VBench prompts, SurgΣ Image2World builder, metric scripts
├── docs/
│   ├── integration.md          #   how to add MedCache to another model
│   └── settings.md             #   MedCache flags for the Cosmos rows of the results table
└── tests/                      # CPU unit tests of the core and the integrations
```

Each folder in `Models/` is the upstream repository at the commit shown, with MedCache added in the inference
entry point only (two files for Cosmos, one for WAN2.1). The README of each model folder lists the changes.

---

## ⚙️ Installation

Set up the model you want to use by following its own instructions, then install the MedCache core into that
environment. The core only depends on PyTorch.

```bash
git clone https://github.com/Ufaqkhan/MedCache.git
cd MedCache
git lfs install && git lfs pull        # example assets of the Cosmos folders are stored with Git LFS
```

| Model | Environment | Install MedCache |
| :--- | :--- | :--- |
| Cosmos-H-Surgical 2B | [Models/Cosmos-H-Surgical/docs/setup.md](Models/Cosmos-H-Surgical/docs/setup.md) | `cd Models/Cosmos-H-Surgical && uv pip install -e ../..` |
| Cosmos-Predict2.5 2B / 14B | [Models/Cosmos-Predict2.5/docs/setup.md](Models/Cosmos-Predict2.5/docs/setup.md) | `cd Models/Cosmos-Predict2.5 && uv pip install -e ../..` |
| WAN2.1 1.3B / 14B | [Models/WAN2.1/INSTALL.md](Models/WAN2.1/INSTALL.md) | `pip install -e .` (from the repository root) |

---

## 🚀 Quick start

Add `--medcache_enabled` to the usual inference command. MedCache runs on a single GPU.

```bash
# Cosmos-H-Surgical 2B, Image2World
cd Models/Cosmos-H-Surgical
python examples/inference.py -i assets/base/coagulation.json -o outputs/medcache --medcache_enabled

# Cosmos-Predict2.5 14B
cd Models/Cosmos-Predict2.5
python examples/inference.py -i assets/base/robot_pouring.json -o outputs/medcache --inference-type=video2world \
    --model 14B/post-trained --medcache_enabled
```

Next to every video the integrations write `<name>_medcache.json` (reused and computed passes, guard vetoes,
domain prior, effective threshold) and `<name>_latency.json` (wall-clock seconds for the sample).

---

## 🧩 Use MedCache with any model

MedCache only needs a denoiser that maps a latent to an output of the same shape and a sampler with a fixed
number of steps. Wrap the denoiser once and reset the cache before every generation:

```python
from medcache import MedCacheConfig, attach

cache = attach(pipe.transformer, MedCacheConfig(num_steps=50, cfg_passes=2), latent_arg="x")

for prompt in prompts:
    cache.reset(prompt=prompt)                 # new generation; applies the optional prompt prior
    video = pipe(prompt, num_inference_steps=50)
    print(cache.last_summary["reuse_rate"])    # fraction of network passes that were reused
```

The latent may be a `[B, C, T, H, W]` tensor or a list of `[C, T, H, W]` tensors. Use `cfg_passes=2` when every
step calls the network for the conditional and then the unconditional branch, and `cfg_passes=1` otherwise. See
[docs/integration.md](docs/integration.md) for the full API, how to check a new integration, and the statistics
MedCache reports.

---

## 🎛️ Configuration

Every setting is a field of `MedCacheConfig` and a command-line flag of the bundled models, with the same syntax
for all of them. The defaults are the paper settings. Three of the Cosmos rows in the results table also raise
kappa, and [docs/settings.md](docs/settings.md) lists the flags for each Cosmos row. On/off settings are switches:
`--medcache_trace` turns one on and `--no-medcache_guard_enabled` turns one off.

| Flag / field | Default | Meaning |
| :--- | :---: | :--- |
| `--medcache_enabled` | off | Enable MedCache. |
| `num_steps` (field only) | from sampler | Visible denoising steps of the sampler. |
| `cfg_passes` (field only) | 2 | Network passes per denoising step: 2 for sequential CFG (cond, then uncond), 1 without CFG. |
| `--medcache_warmup_steps` | 6 | W0: the first denoising steps always run the network. |
| `--medcache_final_steps` | 2 | The last denoising steps always run the network. |
| `--medcache_thresh` | 0.095 | tau: base threshold on the accumulated error. |
| `--medcache_over_thresh_scale` | 1.1 | kappa: an accumulated error of at least kappa * tau_eff always recomputes. |
| `--medcache_risk_beta` | 6.0 | beta: weight of the spatial risk map in the drift (0 disables spatial weighting). |
| `--medcache_structure_weight` | 1.0 | alpha_S: weight of the structural (Sobel) cue. |
| `--medcache_frequency_weight` | 0.75 | alpha_F: weight of the high-frequency (Laplacian) cue. |
| `--medcache_motion_weight` | 1.25 | alpha_M: weight of the relative-motion cue. |
| `--medcache_risk_downsample` | 2 | Average-pooling factor applied before the risk map is computed. |
| `--medcache_risk_refresh_interval` | 1 | Recompute the risk map after every N computed conditional passes. |
| `--medcache_guard_enabled` | True | Enable the optional lazy high-frequency guard. |
| `--medcache_guard_lazy_frac` | 0.2 | eta: the guard runs only once the accumulated error exceeds eta * tau_eff. |
| `--medcache_guard_topk_ratio` | 0.12 | K: fraction of highest-risk locations checked by the guard. |
| `--medcache_guard_max_ratio` | 1.5 | rho: the guard forces a recompute above this Laplacian-energy ratio. |
| `--medcache_domain_prior` | True | Enable the optional prompt-derived domain prior (tau_eff = sigma * tau). |
| `--medcache_trace` | False | Record one row per network pass in the generation summary. |

---

## 📊 Results

Text2World uses the 200 Med-VBench prompts and Image2World 300 SurgΣ samples on CholecT50. Quality is measured with
VBench: imaging quality (IQ), subject consistency (SC), background consistency (BC), motion smoothness (MS), and
their mean (Total). Latency is wall-clock seconds per video, and speedup is relative to the uncached model.

| Model | Setting | Total, uncached | Total, MedCache | Latency (s), uncached | Latency (s), MedCache | Speedup |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Cosmos-H-Surgical 2B | Text2World | 0.862 | 0.837 | 272.00 | 95.00 | **2.86×** |
| Cosmos-H-Surgical 2B | Image2World | 0.850 | 0.850 | 48.65 | 21.05 | **2.31×** |
| Cosmos-Predict2.5 2B | Text2World | 0.916 | 0.899 | 271.00 | 108.00 | **2.51×** |
| Cosmos-Predict2.5 2B | Image2World | 0.792 | 0.795 | 52.14 | 22.91 | **2.28×** |
| Cosmos-Predict2.5 14B | Text2World | 0.896 | 0.895 | 767.97 | 331.40 | **2.32×** |
| Cosmos-Predict2.5 14B | Image2World | 0.865 | 0.870 | 207.26 | 76.80 | **2.70×** |
| WAN2.1 14B | Text2World | 0.904 | 0.891 | 663.52 | 183.09 | **3.62×** |
| WAN2.1 14B | Image2World | 0.885 | 0.883 | 524.44 | 138.97 | **3.77×** |

Of the six Cosmos rows, three use the default settings and three use a larger κ. Their flags are in
[docs/settings.md](docs/settings.md).

<details>
<summary><b>Full Text2World table (all methods)</b></summary>

| Model | Method | IQ | SC | BC | MS | Total | Latency (s) | Speedup |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Cosmos-Predict2.5 2B | Uncached | 0.751 | 0.959 | 0.961 | 0.991 | 0.916 | 271.00 | 1.00× |
| | FasterCache | 0.383 | 0.917 | 0.943 | 0.936 | 0.795 | 102.00 | 2.65× |
| | EasyCache | 0.691 | 0.878 | 0.908 | 0.975 | 0.863 | 198.00 | 1.37× |
| | DiCache | 0.725 | 0.948 | 0.957 | 0.977 | 0.902 | 205.00 | 1.32× |
| | WorldCache | 0.701 | 0.932 | 0.943 | 0.987 | 0.891 | 128.00 | 2.12× |
| | **MedCache** | 0.747 | 0.918 | 0.942 | 0.990 | 0.899 | 108.00 | 2.51× |
| Cosmos-H-Surgical 2B | Uncached | 0.625 | 0.906 | 0.934 | 0.982 | 0.862 | 272.00 | 1.00× |
| | FasterCache | 0.348 | 0.893 | 0.971 | 0.962 | 0.794 | 130.00 | 2.09× |
| | EasyCache | 0.462 | 0.774 | 0.899 | 0.933 | 0.767 | 185.00 | 1.47× |
| | DiCache | 0.445 | 0.868 | 0.930 | 0.981 | 0.806 | 250.00 | 1.09× |
| | WorldCache | 0.467 | 0.877 | 0.929 | 0.984 | 0.814 | 140.00 | 1.94× |
| | **MedCache** | 0.549 | 0.884 | 0.928 | 0.986 | 0.837 | 95.00 | 2.86× |
| WAN2.1 14B | Uncached | 0.713 | 0.947 | 0.968 | 0.990 | 0.904 | 663.52 | 1.00× |
| | EasyCache | 0.713 | 0.933 | 0.963 | 0.987 | 0.898 | 560.62 | 1.18× |
| | FasterCache | 0.711 | 0.929 | 0.961 | 0.986 | 0.897 | 345.58 | 1.92× |
| | DiCache | 0.713 | 0.933 | 0.960 | 0.987 | 0.898 | 562.77 | 1.18× |
| | WorldCache | 0.713 | 0.933 | 0.960 | 0.987 | 0.898 | 561.13 | 1.18× |
| | **MedCache** | 0.704 | 0.925 | 0.949 | 0.987 | 0.891 | 183.09 | 3.62× |
| Cosmos-Predict2.5 14B | Uncached | 0.726 | 0.929 | 0.941 | 0.987 | 0.896 | 767.97 | 1.00× |
| | FasterCache | 0.478 | 0.916 | 0.936 | 0.886 | 0.804 | 442.36 | 1.74× |
| | EasyCache | 0.706 | 0.928 | 0.944 | 0.986 | 0.891 | 434.60 | 1.78× |
| | DiCache | 0.723 | 0.928 | 0.942 | 0.985 | 0.895 | 700.64 | 1.10× |
| | WorldCache | 0.715 | 0.916 | 0.937 | 0.984 | 0.888 | 365.05 | 2.10× |
| | **MedCache** | 0.725 | 0.923 | 0.944 | 0.987 | 0.895 | 331.40 | 2.32× |

</details>

<details>
<summary><b>Full Image2World table (all methods)</b></summary>

| Model | Method | IQ | SC | BC | MS | Total | Latency (s) | Speedup |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Cosmos-Predict2.5 2B | Uncached | 0.640 | 0.718 | 0.850 | 0.959 | 0.792 | 52.14 | 1.00× |
| | FasterCache | 0.377 | 0.510 | 0.708 | 0.920 | 0.629 | 29.24 | 1.78× |
| | EasyCache | 0.620 | 0.720 | 0.851 | 0.960 | 0.788 | 43.59 | 1.20× |
| | DiCache | 0.633 | 0.714 | 0.845 | 0.959 | 0.788 | 36.61 | 1.42× |
| | WorldCache | 0.581 | 0.717 | 0.848 | 0.964 | 0.778 | 27.50 | 1.90× |
| | **MedCache** | 0.628 | 0.723 | 0.862 | 0.968 | 0.795 | 22.91 | 2.28× |
| Cosmos-H-Surgical 2B | Uncached | 0.604 | 0.881 | 0.948 | 0.968 | 0.850 | 48.65 | 1.00× |
| | FasterCache | 0.414 | 0.514 | 0.720 | 0.901 | 0.637 | 23.57 | 2.06× |
| | EasyCache | 0.590 | 0.882 | 0.947 | 0.970 | 0.847 | 31.45 | 1.55× |
| | DiCache | 0.577 | 0.861 | 0.934 | 0.965 | 0.834 | 29.25 | 1.66× |
| | WorldCache | 0.587 | 0.864 | 0.933 | 0.973 | 0.839 | 26.12 | 1.86× |
| | **MedCache** | 0.592 | 0.884 | 0.950 | 0.973 | 0.850 | 21.05 | 2.31× |
| WAN2.1 14B | Uncached | 0.719 | 0.876 | 0.956 | 0.987 | 0.885 | 524.44 | 1.00× |
| | FasterCache | 0.718 | 0.877 | 0.956 | 0.987 | 0.884 | 247.14 | 2.12× |
| | EasyCache | 0.709 | 0.880 | 0.955 | 0.987 | 0.883 | 181.03 | 2.90× |
| | DiCache | 0.719 | 0.876 | 0.957 | 0.987 | 0.885 | 257.32 | 2.04× |
| | WorldCache | 0.717 | 0.876 | 0.956 | 0.986 | 0.884 | 259.49 | 2.02× |
| | **MedCache** | 0.717 | 0.876 | 0.953 | 0.985 | 0.883 | 138.97 | 3.77× |
| Cosmos-Predict2.5 14B | Uncached | 0.677 | 0.865 | 0.937 | 0.980 | 0.865 | 207.26 | 1.00× |
| | FasterCache | 0.474 | 0.512 | 0.722 | 0.886 | 0.649 | 130.27 | 1.59× |
| | EasyCache | 0.671 | 0.870 | 0.944 | 0.981 | 0.867 | 102.85 | 2.02× |
| | DiCache | 0.671 | 0.860 | 0.931 | 0.980 | 0.861 | 162.43 | 1.28× |
| | WorldCache | 0.655 | 0.825 | 0.911 | 0.980 | 0.843 | 91.74 | 2.26× |
| | **MedCache** | 0.678 | 0.872 | 0.945 | 0.984 | 0.870 | 76.80 | 2.70× |

</details>

<p align="center">
  <img src="assets/videos/all_methods.gif" width="900" alt="All caches on the same Cosmos-H-Surgical 2B Image2World input">
  <br><em>Every method on the same Cosmos-H-Surgical 2B Image2World input, prompt and seed.</em>
</p>

<p align="center">
  <img src="assets/figures/qualitative_i2w.jpg" width="900" alt="Qualitative Image2World comparison">
  <br><em>Image2World on Cosmos-H-Surgical 2B. WorldCache shows texture artifacts around the active tool-tissue
  region (red boxes); MedCache stays close to the uncached rollout (green boxes).</em>
</p>

<p align="center">
  <img src="assets/figures/risk_map.png" width="950" alt="Risk cues and combined risk map">
  <br><em>The three risk cues and the combined risk map on a generated frame. The highest responses fall on the
  instrument-tissue interaction.</em>
</p>

To reproduce the evaluation (data preparation, batch generation, VBench Total, latency and same-seed PSNR/SSIM),
see [Evaluation/README.md](Evaluation/README.md).

---

## ✅ Tests

The tests run on CPU and need only PyTorch and pytest:

```bash
pip install -e ".[test]"
pytest
```

They cover the risk map, the prompt prior, the reuse schedule (warm-up and final steps, CFG mirroring, guard
vetoes, borderline resets, autocast), tensor and list latents, and checks that the three model integrations
expose the same flags and defaults as the core.

---

## 🙏 Acknowledgements

MedCache builds on the following open-source projects:

- **[Cosmos-Predict2.5](https://github.com/nvidia-cosmos/cosmos-predict2.5)**: NVIDIA's world foundation models.
- **[Cosmos-H-Surgical](https://github.com/NVIDIA-Medtech/Cosmos-H-Surgical)**: the surgical world model of the NVIDIA MedTech Open Models.
- **[WAN2.1](https://github.com/Wan-Video/Wan2.1)**: open video foundation models.
- **[VBench](https://github.com/Vchitect/VBench)**: the video generation benchmark used for quality evaluation.
- **[MedGen](https://github.com/FreedomIntelligence/MedGen)**, **[SurgΣ](https://surgsigma.github.io/)** and
  **[CholecT50](https://github.com/CAMMA-public/cholect50)**: evaluation prompts and surgical data.
- **[EasyCache](https://github.com/H-EmbodVis/EasyCache)**, **[WorldCache](https://github.com/umair1221/WorldCache)**,
  **[DiCache](https://github.com/Bujiazi/DiCache)** and **[FasterCache](https://github.com/Vchitect/FasterCache)**: the training-free caches we compare with.

---

## 📝 Citation

```bibtex
@inproceedings{khan2026medcache,
  title     = {MedCache: Training-Free Spatially Aware Caching for Accelerated Medical Video Generation},
  author    = {Khan, Ufaq and Nawaz, Umair and Silva, Sathira and Saeed, Numan and Sheikh, Muhammad Umer and Bilal, Muhammad and Qadir, Junaid and Maier-Hein, Lena and Xie, Yutong and Khan, Muhammad Haris},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```

## 📄 License

The MedCache code (`medcache/`, `Evaluation/`, `tests/`) is released under the [Apache 2.0 License](LICENSE). The
model folders keep their upstream licenses: Apache 2.0 for the code of Cosmos-Predict2.5, Cosmos-H-Surgical and
WAN2.1; the Cosmos-H-Surgical weights are under the NVIDIA OneWay Noncommercial License
([Models/Cosmos-H-Surgical/LICENSE.weights](Models/Cosmos-H-Surgical/LICENSE.weights)). MedCache is a research
tool and is not intended for clinical use.
