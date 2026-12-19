# JF lens: pullback of behaviour space metric to activation space

An extension of the J++ lens (<https://github.com/safety-research/jpp_lens>) for Qwen3.5-9B.

J++ keeps several expert Jacobians, each averaged over a cluster of source activations, and learns weights to combine them. This repository keeps that merge step unchanged and changes how the clusters are formed: source activations are linked in a kNN graph, edges are weighted by a metric on the model's output distribution (Fisher pullback, tangent-Euclidean, or Bhattacharyya), geodesic distances are computed on the graph, and the nodes are cut into eight experts by spectral clustering.

The pipeline was first run at layer 20. The `multilayer/` folder repeats it automatically for any set of layers (all even layers of the model by default) and compares five lenses on each: global-average Jacobian, Bhattacharyya, Euclid, Fisher and the J++ k-means recipe.

LessWrong write-up: [`JF Lens`](https://www.lesswrong.com/posts/9MexcctBhkBcjHzBw/jf-lens-4).

## What is built on prior work and what is new

| Built on prior work | Added here |
|---|---|
| J++ lens code: expert weight fitting (`ExpertWeightingFitter`), readout tasks and scoring | Stage 1 R-LRP source Jacobians and Fisher pullbacks per source position |
| Fisher metric of the token distribution as a Riemannian metric on hidden states (Mabrok, arXiv:2603.22301) | Tangent-space restriction, kNN graph, geodesics, spectral clustering (Stage 2) |
| Flat / density / Fisher-pullback geometries and Bhattacharyya distance (Wurgaft et al., arXiv:2605.05115) | Control partitions, multi-seed comparison, evaluation harness (Stage 3, 3b, 3c) |
| TwoNN intrinsic dimension (Facco et al., 2017); local PCA as a tangent-space estimator | Automated multi-layer driver with resume and per-layer cleanup, J++ k-means and raw k-means baselines, leave-one-task-out and random-partition controls (`multilayer/`) |

## Pipeline for one layer

Run in this order. Each notebook launches its worker through Slurm (`srun`) and edits one `BASE` path at the top.

| Step | Worker | Notebook |
|---|---|---|
| 0. Activations, TwoNN dimension, local tangent bases | `geometry_worker.py` | `run_geometry_airawat_corrected.ipynb` |
| 1. R-LRP Jacobians and Fisher pullbacks | `rlrp_worker.py` | `run_rlrp_airawat_full_1000.ipynb` |
| 2. kNN graph, geodesics, spectral clustering, expert Jacobians | `stage2_worker.py` | `run_stage2_airawat.ipynb` |
| 3. Learn expert weights and evaluate | `stage3_worker.py` | `run_stage3_airawat.ipynb` |
| 3b. Control partitions (random, position, prompt, k-means, L2 graph, hop graph) | `stage2b_controls.py`, `stage3_controls_worker.py` | `run_stage3_controls_airawat.ipynb` |
| 3c. Multi-seed k-means vs Fisher | `stage2c_seeds.py`, `stage3_controls_worker.py` | `run_stage3_seeds_airawat.ipynb` |

The Stage 1 Jacobians are stored in fp16 and take about 430 GB (100 prompts x 128 sources x 4096 x 4096).

## Automated multi-layer run (`multilayer/`)

`multilayer/run_layers.py` runs the whole pipeline (steps 0 to 3 above, plus the baselines and controls) for each requested layer, one layer after another, and deletes the large intermediate files of a layer once its results are safe. It is built to be stopped and restarted at any time, because GPU time on a shared cluster comes in chunks.

**Lenses compared at every layer.** All five use the same R-LRP Jacobians, the same 100 prompts and the same weight fitting and readout evaluation. Only the partition into eight experts differs.

| Lens | Experts |
|---|---|
| Global average | one pooled Jacobian |
| Bhattacharyya | spectral clustering of the geodesic graph, edges = Bhattacharyya distance of the output distributions |
| Euclid | same graph, edges = Euclidean length of the tangent-space displacement |
| Fisher | same graph, edges = Fisher-pullback length |
| J++ (k-means) | J++ recipe: unit-normalise and centre the activations, PCA to 64 dimensions, Euclidean k-means with 8 clusters |

The logit lens is scored as a floor. Controls are a random partition with the Fisher cluster sizes (`rand`), k-means on the raw centred activations (`kmx`), and leave-one-task-out transfer on the layers given by `--loto-layers`.

**Metric.** Recall@10 per evaluation file (association, multihop, multilingual, poetry, typo) and their macro mean, over 5 clustering seeds x 5 item splits. Weights are fitted on 20% of the items and scored on the other 80%.

**Steps per layer** (each leaves a marker in `multilayer_run/state/`, so a restart continues at the first unfinished step): `geo_extract`, `geo_merge`, `geo_twonn`, `geo_tangent`, `rlrp`, `prep`, `partitions`, `score`, `analyze`, `cleanup`. R-LRP resumes per prompt. `cleanup` refuses to run unless every scoring unit exists.

**Kept per layer** (a few MB): scoring ranks and learned weights, partition labels and diagnostics, TwoNN summary, per-step timings, item-level hit tables. **Deleted at cleanup:** activations, tangent bases, Jacobians, Fisher matrices, probabilities, the kNN graph and all expert Jacobians.

### Running it

Notebook (Jupyter on the cluster): open `multilayer/run_multilayer_airawat.ipynb`, set the paths and Slurm names in the config cell, run the checks, then the canary (layer 30, 12 prompts, separate folder), then the start cell. Rerun the start cell after any interruption. The monitor cell prints the step table (`x` = done, `.` = not done) and the log tail. The STOP cell makes the driver exit cleanly within seconds. The figures cell rebuilds the combined tables and figures from the finished layers.

Command line:

```
python multilayer/run_layers.py --base <JF_lens> --layers 28,24,20,16,12,8 --world 4 --deadline-hours 12
```

- `--deadline-hours` stops cleanly before a step that would not finish within the time limit. Set it to the remaining allocation minus about 0.4 h.
- Stop with `touch multilayer_run/STOP`. Exit code 3 means paused; run the same command to resume.
- `--status` prints the step table, `--aggregate` rebuilds tables and figures, `--keep-going` continues with the next layer after a failure, `--loto-layers 12,20,28` chooses where leave-one-task-out runs.
- `python multilayer/selftest.py` runs the state machine, resume, scoring hand-off, cleanup and figures with stub workers on CPU. It does not exercise the GPU workers.

### Outputs

`multilayer_run/results/L<layer>/` holds the per-layer files above. `multilayer_run/results/*.csv`, `multilayer_run/figures/fig1` to `fig7` and `multilayer_run/REPORT.md` are written by `--aggregate`: macro recall@10 by layer, per-evaluation curves, gain over the global average (paired bootstrap over held-out items), controls, leave-one-task-out, and partition structure (seed stability, agreement with the J++ partition, TwoNN dimension).

### Cost

Measured on four A100 40 GB GPUs with 100 prompts: R-LRP took 48 min at layer 30, 67 min at layer 28 and 86 min at layer 26, about 19 minutes more for every two layers further down (the averaged Jacobian is back-propagated through the blocks above the source layer). The other steps take roughly 1 h per layer (geometry about 8 min, `prep` 2 min, `partitions` about 32 min, `score` about 27 min, cleanup about 10 min). A layer needs about 520 GB of scratch while it runs; the driver refuses to start a layer with less than `--min-free-gb` free.

### Notes

- **Prompt files.** The geometry steps (activations, TwoNN, tangent bases) run on all 1000 query prompts and the 4000 reference prompts. R-LRP, the graph, the clustering and the evaluation use the first 100 query prompts (N = 12,700 nodes). `data/query.json` in the run folder must therefore be the full 1000-prompt file.
- **R-LRP environment.** The R-LRP worker needs a virtual environment without `flash-linear-attention` and `causal-conv1d`.
- **R-LRP gates.** The R-LRP rule gates (duality, Jbar-vs-JVP) are checked at each layer and a failing gate stops that layer unless `--ignore-gate-failures` is given.

More detail, including caveats, is in `multilayer/README.md`.

## Setup

- Python 3.10. Versions that were used: torch 2.6.0+cu124, transformers 5.20.2, safetensors 0.8.0, huggingface_hub 2.6.0, accelerate 1.15.0, plus numpy, scipy, pandas, pyarrow and matplotlib. The A100 cluster driver supports CUDA 12.4 at most, so a torch build for a newer CUDA (for example the default PyPI wheel today) will not run there.
- Clone `safety-research/jpp_lens` (the report was built against commit `d7efc0d`) and point the notebooks' `REPO` path to it.
- Developed on four NVIDIA A100 40 GB nodes under Slurm. The notebooks hard-code the cluster paths in `BASE`; change them for your machine.

## Results at layer 20 (Qwen3.5-9B, 384 items, held-out macro recall@10)

| Lens | Score |
|---|---|
| Logit lens | 0.067 |
| Global-average Jacobian | 0.198 |
| Learned weights, Bhattacharyya experts | 0.213 |
| Learned weights, Euclid experts | 0.259 |
| Learned weights, Fisher experts | 0.340 |

Random, position and prompt partitions do not reproduce the Fisher result. Plain k-means on the raw activations does about as well as Fisher on its better seeds: 5 of 24 k-means seeds score at least as high as the Fisher partition, so the repository does not claim Fisher beats k-means. This table is one model and one layer; scores are not comparable to J++ numbers that take the best of several layers. Details and controls are in the write-up. The multi-layer comparison is produced by `multilayer/` as described above.

## Data

`prompt_data/` holds the WikiText-derived prompt sets used by the geometry and Stage 1 notebooks (`reference_4000.json`, `query_1000.json`; 128 tokens per prompt, Qwen3.5-9B tokenizer, no prompt shared between the two files). `results/stage3_controls_results.zip` holds the per-item rank tables from the controls run.

## Not included

Stage outputs (`stage2_out`, `stage3_out`, several GB), the multi-layer run folder (`multilayer_run/`) and the virtual environment are not in the repository.
