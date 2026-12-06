# Evaluation

This folder holds the evaluation data and scripts behind the paper's main
tables. Every run writes, next to each video, `<name>_latency.json`
(wall-clock seconds from the start of the sample to the saved video) and, with
MedCache enabled, `<name>_medcache.json` (reused passes, guard vetoes,
effective threshold).

| file | purpose |
| --- | --- |
| `Med-VBench/prompts.jsonl` | the 200 Text2World prompts (Med-VBench) |
| `SurgSigma-I2W/prepare_i2w.py` | builds the 300 Image2World samples from SurgΣ and CholecT50 |
| `run_wan.py` | runs WAN2.1 `generate.py` over an evaluation jsonl |
| `summarize_run.py` | mean latency, reuse rate and speedup of a run folder |
| `vbench_total.py` | IQ, SC, BC, MS and Total from VBench results |
| `fidelity.py` | PSNR and SSIM of cached videos against the uncached videos of the same seed |

## Data

**Text2World (Med-VBench).** `Med-VBench/prompts.jsonl` contains the 200 test
prompts of MedVideoCap-55K (Apache-2.0), released with
[MedGen](https://github.com/FreedomIntelligence/MedGen)
([arXiv:2507.05675](https://arxiv.org/abs/2507.05675)), one Cosmos Text2World
sample per line.

**Image2World (SurgΣ on CholecT50).** The 300 samples come from the
conditional generation annotations of
[SurgΣ](https://huggingface.co/datasets/SurgSigma/SurgSigma-DB) on the
[CholecT50](https://github.com/CAMMA-public/cholect50) videos. Both datasets
are licensed CC BY-NC-SA 4.0 and are not redistributed here. Download them and
build the set with

```bash
python Evaluation/SurgSigma-I2W/prepare_i2w.py \
    --surgsigma_json /path/to/SurgSigma_v0.1_T50subset.json \
    --cholect50_root /path/to/CholecT50 --output_dir data/i2w
```

which writes `data/i2w/i2w.jsonl` and the conditioning frames in
`data/i2w/frames/`. The selection is deterministic and gives the 300 samples
used in the paper.

## Generating videos

Generate every set twice with identical settings: once uncached (the
reference) and once with MedCache. Run on one GPU with nothing else on it, as
latency is part of the result. Keep the sample order the same in both runs: Cosmos
draws some random numbers outside the per-sample seed, so a sample's video
depends on its position in a multi-sample run, and same-seed PSNR/SSIM is only
meaningful between runs that process the samples in the same order.

Cosmos models read the jsonl files directly:

```bash
cd Models/Cosmos-H-Surgical
python examples/inference.py -i /path/to/data/i2w/i2w.jsonl -o outputs/i2w_baseline
python examples/inference.py -i /path/to/data/i2w/i2w.jsonl -o outputs/i2w_medcache --medcache_enabled
```

These commands use the default settings. The flags for the other rows of the
results table are listed in [docs/settings.md](../docs/settings.md).

WAN2.1 generates one sample per call; `run_wan.py` loops over a jsonl and
passes everything after `--` to `generate.py`:

```bash
python Evaluation/run_wan.py --samples Evaluation/Med-VBench/prompts.jsonl --output_dir outputs/wan_t2w_medcache -- \
    --task <task> --size <size> --ckpt_dir /path/to/checkpoint --medcache_enabled
```

## Scoring

Speed and reuse, with the speedup computed as the ratio of mean latencies over
the shared samples:

```bash
python Evaluation/summarize_run.py outputs/i2w_medcache --baseline outputs/i2w_baseline
```

Quality is measured with [VBench](https://github.com/Vchitect/VBench) on four
dimensions. Total is their mean:

```bash
vbench evaluate --videos_path outputs/i2w_medcache --mode custom_input \
    --dimension "imaging_quality subject_consistency background_consistency motion_smoothness" \
    --output_path evaluation/i2w_medcache
python Evaluation/vbench_total.py evaluation/i2w_medcache/*_eval_results.json
```

The four dimensions are passed as one quoted string: the `vbench evaluate` command of
VBench 0.1.5 (the current pip release) takes `--dimension` as a single argument and
forwards it to its evaluation script, which splits it.

Same-seed fidelity to the uncached videos (FFmpeg `psnr` and `ssim` filters):

```bash
python Evaluation/fidelity.py --reference outputs/i2w_baseline --candidate outputs/i2w_medcache
```
