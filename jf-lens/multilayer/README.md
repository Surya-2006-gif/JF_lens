# Multi-layer JF-lens experiment

Extends the layer-20 study to **every even layer** of Qwen3.5-9B and compares five Jacobian lenses by **macro recall@10**:

| method | what the 8 experts are |
|---|---|
| global average | one pooled R-LRP Jacobian (the R-lens baseline) |
| Bhattacharyya | spectral clustering of the geodesic graph, edges = Bhattacharyya distance of the output distributions |
| Euclid | same graph, edges = tangent-space Euclidean distance |
| Fisher | same graph, edges = Fisher-pullback length |
| J++ (k-means) | J++ recipe: unit-normalise the centred activations, PCA to 64 dims, k-means with 8 clusters (Euclidean) |

All methods use the same R-LRP Jacobians, the same 100 prompts and the same weight fitting and readout evaluation (`stage3_controls_worker.py`, i.e. the J++ `ExpertWeightingFitter` on 20 % of the items, scored on the held-out 80 %). Only the partition into experts differs.

## What is measured
- **recall@10 per evaluation file** (association, multihop, multilingual, poetry, typo) and their **macro mean**, using the same convention as your earlier notebooks (`rank > 0`, hit = `rank <= 10`, item score = mean over the item's intermediates, mean over held-out items).
- **5 clustering seeds x 5 split seeds** per method. The three geodesic metrics compute the geodesic matrix and spectral embedding once per layer; the clustering seed varies the k-means on the embedding. J++ and the raw k-means vary the k-means seed. The 5 split seeds (0-4) choose which items fit the weights. Bands in the figures are the sd over clustering seeds (global average and logit lens have none, so their band is the sd over splits).
- Logit lens is scored alongside as a floor.

## Extra experiments (the three you left open)
1. **Random-partition null** (`rand_s*`): the Fisher labels randomly permuted, same cluster sizes. Tells you what learned weights over eight arbitrary experts already buy.
2. **J++ ablation** (`kmx_s*`): k-means directly on the raw centred activations, without unit-normalisation and PCA. Separates "any k-means" from the J++ preprocessing.
3. **Leave-one-task-out** (LOTO) on layers 6, 12, 20, 26 (`--loto-layers`): weights fitted on four tasks, scored on the fifth, clustering seed 0 of each method. A harder transfer test than the within-task splits.

Cheap diagnostics from the labels (no extra GPU): seed stability (ARI between clustering seeds), agreement of each metric with the J++ partition (ARI) and the TwoNN intrinsic dimension per layer (`fig7`).

## Files
```
multilayer/
  run_layers.py                 driver: per-layer state machine, resume, cleanup, deadline/STOP handling
  ml_partitions.py              one GPU process per layer: all partitions + one pass over the Jbar files for all experts
  ml_analyze.py                 per-layer tables, combined tables, figures, REPORT.md
  run_multilayer_airawat.ipynb  notebook driver (canary, background start, monitor, stop, sbatch chain, figures)
  selftest.py                   CPU self-test with stub workers (no model, no Slurm)
stage3_controls_worker.py       (one level up, updated in place) adds --loto-prefixes; otherwise unchanged
```
Put `multilayer/` inside `JF_lens/` next to the existing workers, and re-upload the updated `stage3_controls_worker.py`.

## Per layer, in order (each step leaves a marker in `multilayer_run/state/`)
`geo_extract, geo_merge, geo_twonn, geo_tangent` (activations, TwoNN, tangent bases for the 100 query prompts) -> `rlrp` (Jbar, Fisher, probabilities; resumes per prompt) -> `prep` (node table, kNN graph) -> `partitions` (labels for 22 partitions + experts in one Jbar pass) -> `score` (one warm-up GPU grades items and writes reference lenses, then all GPUs pull partitions from a claim directory) -> `analyze` -> `cleanup`.

`cleanup` refuses to run unless every scoring unit exists. It then deletes the whole `work/L<layer>` folder: activations, tangent bases, Jbar, Fisher, probabilities, the kNN graph, all expert Jacobians and the residual cache. Kept per layer (a few MB): ranks and learned weights for every unit, partition labels and diagnostics, TwoNN summary, timings.

## Running it
Notebook: open `run_multilayer_airawat.ipynb`, run cells 1-2, the **canary** (layer 30, 12 prompts, separate folder), then cell 4. Rerun cell 4 after any interruption. Without Jupyter: the sbatch cell writes a script that chains jobs with `--dependency=singleton`; each stops cleanly before its time limit and the next resumes.

CLI: `python multilayer/run_layers.py --base <JF_lens> --layers 30,28,...,2 --world 4 --deadline-hours 15.5`
- Stop: `touch multilayer_run/STOP` (or Ctrl-C, or the time limit). Exit code 3 = paused, rerun to resume.
- `--status` shows the step table, hours spent and R-LRP progress; `--aggregate` rebuilds tables and figures from the finished layers.
- `--keep-going` continues with the next layer after a failure (the error is saved in `results/L<layer>/error.txt`). R-LRP gate failures stop a layer unless `--ignore-gate-failures`.
- Layers default to 30, 28, ..., 2 (cheapest R-LRP first). Layer 0 is not included; add it with `--layers`.

## Cost estimate (please treat as an estimate; only layer 20 has been timed)
- Disk: about 450-480 GB of scratch while a layer runs (Jbar ~430 GB for 100 prompts, probabilities 13 GB, experts ~12 GB, activations a few GB). The driver refuses to start a layer with less than `--min-free-gb` (520) free. Permanent results are tiny.
- Time: R-LRP at layer 20 took ~2.6 h for 100 prompts on 4 GPUs. The averaged Jacobian is backpropagated through the layers above the source layer, so I assume its cost grows roughly with `32 - layer` (about 1 h at layer 30, about 6 h at layer 2). Summed over layers 2-30 that is on the order of 50 h. The other steps are about 1.5-2 h per layer (geometry ~15 min, kNN ~5 min, partitions ~40 min, scoring ~30 min, deleting 430 GB ~10 min). Expect **roughly 3 days of 4-GPU time in total**, in chunks of any size. `--status` reports the measured hours per layer so you can revise this after the first two layers.
- To shrink it: `--layers 8,14,20,26,30`, or `--n-prompts 50` (halves R-LRP time and disk, changes N from 12,700 to 6,350 nodes; do it for all layers or none).

## Caveats
- **Tested here only with stub workers** on synthetic data (`python selftest.py`): the state machine, resume after a crash, the real Stage-2 `prep`, the real `ml_partitions.py`, scoring hand-off, cleanup and the figures. The GPU workers themselves were not run on layers other than 20. Run the canary first.
- The R-LRP rule gates (duality, Jbar-vs-JVP) were only ever checked at layer 20; at other layers they may behave differently, which is why a failing gate stops the layer.
- The `partitions` step reuses `stage2_worker.py` (edge weights, geodesics, affinity, k-means) and `stage2b_controls.py` unchanged. The GPU geodesics are checked against scipy Dijkstra on 4 random sources (abort if rel. error > 1e-3), and every labelling must reproduce the same global-mean Jacobian (abort if > 1e-3).
- Clustering seeds change only the k-means on the spectral embedding for the three geodesic metrics, as in the earlier seed study; they do not rebuild the kNN graph (one graph, 100 prompts).
- J++ here is the clustering recipe from the J++ post as you described it (unit-normalise, centre, PCA-64, Euclidean k-means, 8 experts) feeding the same weight fitting as the other methods; it is not a run of the J++ repo's own pipeline.
- The model grades the items itself (`model_correctness.csv`, from the first layer), as in the layer-20 run; the filter is shared across layers.
