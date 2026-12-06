# Settings for the Cosmos rows of the results table

The MedCache defaults are the paper settings: τ = 0.095, κ = 1.1, β = 6.0, 6 warm-up steps, 2 final steps,
η = 0.2, K = 0.12 and ρ = 1.5. The main flags are described under Configuration in the [README](../README.md),
and every setting in [medcache/config.py](../medcache/config.py).

Three of the six Cosmos rows of the results table use the defaults unchanged. The other three also keep τ and
every other default, and only raise κ (`--medcache_over_thresh_scale`), the multiple of τ<sub>eff</sub> at which the
accumulated error always forces the network to run.

| Model | Setting | MedCache flags |
| :--- | :--- | :--- |
| Cosmos-H-Surgical 2B | Text2World | `--medcache_enabled --medcache_over_thresh_scale 1.3` |
| Cosmos-H-Surgical 2B | Image2World | `--medcache_enabled` |
| Cosmos-Predict2.5 2B | Text2World | `--medcache_enabled --medcache_over_thresh_scale 2.0` |
| Cosmos-Predict2.5 2B | Image2World | `--medcache_enabled --medcache_over_thresh_scale 1.8` |
| Cosmos-Predict2.5 14B | Text2World | `--medcache_enabled` |
| Cosmos-Predict2.5 14B | Image2World | `--medcache_enabled` |

WAN2.1 14B is not listed yet.

Cosmos-Predict2.5 2B needs the largest κ. Its output responds several times more strongly to a change of its
input than the other Cosmos models do (the sensitivity *k* in the drift), so its accumulated error reaches
κτ<sub>eff</sub> after fewer steps.

For example, Cosmos-H-Surgical 2B Text2World on the Med-VBench prompts:

```bash
cd Models/Cosmos-H-Surgical
python examples/inference.py -i ../../Evaluation/Med-VBench/prompts.jsonl -o outputs/t2w_medcache \
    --medcache_enabled --medcache_over_thresh_scale 1.3
```

In Python, set the same field of the config, for example `MedCacheConfig(over_thresh_scale=1.3, ...)`.
