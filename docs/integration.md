# Adding MedCache to a new model

MedCache needs no training and no change to the network. It wraps the forward
pass of the denoiser (the DiT that is called once or twice per sampling step)
and decides, pass by pass, whether to run it or to reuse the cached residual
`output - input` of the same classifier-free-guidance branch. This page covers
everything an integration has to provide. The three bundled integrations
(`Models/Cosmos-H-Surgical`, `Models/Cosmos-Predict2.5`, `Models/WAN2.1`) are
worked examples of it.

## Requirements on the sampler

MedCache works with samplers that satisfy three conditions:

1. **The denoiser maps a latent to a tensor of the same shape.** The latent is a
   `[B, C, T, H, W]` tensor (Cosmos style) or a list of `[C, T, H, W]` tensors
   (WAN style). Velocity, noise and x0 predictions are all fine.
2. **A fixed number of denoising steps per generation**, known before sampling.
3. **A fixed pass order inside a step.** With sequential classifier-free
   guidance every step calls the denoiser twice, conditional first and
   unconditional second (`cfg_passes=2`). Without guidance, or with batched
   guidance (cond and uncond in one call), every step calls it once
   (`cfg_passes=1`).

Inference must run on a single process. With context or sequence parallelism
each rank would take its own decisions, so the bundled integrations refuse to
start in that case.

## Three lines of code

```python
from medcache import MedCacheConfig, attach

cache = attach(pipe.transformer, MedCacheConfig(num_steps=50, cfg_passes=2), latent_arg="x")

for prompt in prompts:
    cache.reset(prompt=prompt, sample_name=name)  # before every generation
    video = pipe(prompt, num_inference_steps=50)
    print(cache.last_summary["reuse_rate"])
```

* `attach(module, config, latent_arg=...)` replaces `module.forward` with a
  wrapper. The latent is read from the keyword `latent_arg` or, if that keyword
  is not passed, from the first positional argument. `detach(module)` restores
  the original forward.
* `reset(prompt=..., sample_name=..., num_steps=...)` starts a generation: it
  clears the cache state, applies the optional prompt prior and, if given,
  changes the number of steps (Cosmos reads it per sample). It returns the
  `DomainPrior` that was applied.
* After `num_steps * cfg_passes` passes the controller stores the generation's
  statistics in `cache.last_summary`, appends them to `cache.completed`, and
  starts over. Pipelines that generate several chunks per sample (for example
  Cosmos autoregressive mode) therefore get one summary per chunk without
  further calls.

If wrapping `forward` is not convenient, call the controller directly around
the network call:

```python
from medcache import MedCache

cache = MedCache(MedCacheConfig(num_steps=50))
cache.reset(prompt=prompt)
...
noise_pred = cache.step(latents, lambda: transformer(latents, t, **kwargs))
```

## Choosing the settings

The defaults are the paper settings (Appendix A.6). For the bundled Cosmos
models, [settings.md](settings.md) lists the flags used for each of their rows
in the results table. When adapting MedCache to a new model:

* `num_steps` and `cfg_passes` describe the sampler and must match it.
* `thresh` (tau) is the main speed-quality knob; `over_thresh_scale` (kappa)
  sets how far above it a reuse can still be accepted. A good first check is a
  run with `thresh=0`, which never reuses and must reproduce the uncached video
  exactly; then raise `thresh` until the speedup and quality fit your use.
* `domain_prior` scales tau with a keyword prior written for medical prompts.
  It leaves prompts without medical keywords unchanged (sigma = 1). Disable it
  for other domains, or edit `medcache/prior.py`.
* `trace=True` records one row per pass (decision, accumulated error, guard
  ratio), which helps when tuning.

## Statistics

`cache.summary()` (and every entry of `cache.completed`) is a JSON-ready dict:

| key | meaning |
| --- | --- |
| `sample_name`, `domain`, `domain_scale`, `tau_eff` | the generation and its effective threshold |
| `num_passes`, `computed_passes`, `reused_passes`, `reuse_rate` | network passes run and reused |
| `guard_vetoes` | reuses rejected by the lazy guard |
| `k_final` | last output/input change ratio |
| `config` | the full `MedCacheConfig` |
| `trace` | per-pass rows when `trace=True` |

## Command-line flags

For argparse scripts, `medcache.cli.add_arguments(parser)` adds
`--medcache_enabled` and one `--medcache_<setting>` flag per setting, with the
paper defaults and the same help text as the config;
`MedCacheConfig.from_prefixed(args, num_steps=..., cfg_passes=...)` builds the
config from the parsed arguments. `Models/WAN2.1/generate.py` uses exactly this.
The Cosmos integrations declare the same fields in their pydantic
`SetupArguments`, and `tests/test_integrations.py` checks that they stay in sync
with the core.

## Checking a new integration

1. `thresh=0` reproduces the uncached output bit for bit (no reuse at all). Run this check with the cuDNN
   auto-tuner off (`torch.backends.cudnn.benchmark = False`; Cosmos turns it on when it loads the model).
   With the auto-tuner on, the buffers MedCache keeps on the GPU can change which convolution algorithms
   are picked, and the video then differs by rounding (about 45 dB PSNR) although every pass ran.
2. With the default settings, `reused_passes > 0` and the trace shows the
   conditional and unconditional passes of each step taking the same decision.
3. The first `warmup_steps` and the last `final_steps` steps are computed.
