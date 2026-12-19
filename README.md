# JF lens: pullback of behaviour space metric to activation space

An extension of the J++ lens (<https://github.com/safety-research/jpp_lens>) for Qwen3.5-9B, layer 20.

J++ keeps several expert Jacobians, each averaged over a cluster of source activations, and learns weights to combine them. This repository keeps that merge step unchanged and changes how the clusters are formed: source activations are linked in a kNN graph, edges are weighted by a metric on the model's output distribution (Fisher pullback, tangent-Euclidean, or Bhattacharyya), geodesic distances are computed on the graph, and the nodes are cut into eight experts by spectral clustering.

LessWrong write-up: [`JF Lens`](https://www.lesswrong.com/posts/9MexcctBhkBcjHzBw/jf-lens-4).

## What is built on prior work and what is new

| Built on prior work | Added here |
|---|---|
| J++ lens code: expert weight fitting (`ExpertWeightingFitter`), readout tasks and scoring | Stage 1 R-LRP source Jacobians and Fisher pullbacks per source position |
| Fisher metric of the token distribution as a Riemannian metric on hidden states (Mabrok, arXiv:2603.22301) | Tangent-space restriction, kNN graph, geodesics, spectral clustering (Stage 2) |
| Flat / density / Fisher-pullback geometries and Bhattacharyya distance (Wurgaft et al., arXiv:2605.05115) | Control partitions, multi-seed comparison, evaluation harness (Stage 3, 3b, 3c) |

## Pipeline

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

## Setup

- Python 3.10, torch 2.6.0+cu124. Install the rest with `pip install -r requirements.txt`.
- Clone `safety-research/jpp_lens` (the report was built against commit `d7efc0d`) and point the notebooks' `REPO` path to it.
- Developed on four NVIDIA A100 40 GB nodes under Slurm. The notebooks hard-code the cluster paths in `BASE`; change them for your machine.

## Results (Qwen3.5-9B, layer 20, 384 items, held-out macro recall@10)

| Lens | Score |
|---|---|
| Logit lens | 0.067 |
| Global-average Jacobian | 0.198 |
| Learned weights, Bhattacharyya experts | 0.213 |
| Learned weights, Euclid experts | 0.259 |
| Learned weights, Fisher experts | 0.340 |

Random, position and prompt partitions do not reproduce the Fisher result. Plain k-means on the raw activations does about as well as Fisher on its better seeds: 5 of 24 k-means seeds score at least as high as the Fisher partition, so the repository does not claim Fisher beats k-means. One model and one layer only; scores are not comparable to J++ numbers that take the best of several layers. Details and controls are in the write-up.

## Data

`prompt_data/` holds the WikiText-derived prompt sets used by the geometry and Stage 1 notebooks (`reference_4000.json`, `query_1000.json`). `results/stage3_controls_results.zip` holds the per-item rank tables from the controls run.

## Not included

Stage outputs (`stage2_out`, `stage3_out`, several GB) and the virtual environment are not in the repository.
