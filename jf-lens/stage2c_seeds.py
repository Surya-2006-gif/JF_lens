#!/usr/bin/env python
"""Stage 2c: many seeds of k-means and of the spectral (geodesic) clustering, built in low-disk ROUNDS.

Question this answers: is the Fisher partition's score inside the spread of plain k-means partitions? One run of each
cannot tell (k-means seeds scored 0.27, 0.36, 0.27). This script creates, for the same 12,700 nodes and K=8:
  km_<s>   k-means on the raw activations, seed s (s = km-first-seed ...), best of --kmeans-inits starts (same as kmeansx_*)
  fs_<s>   spectral clustering of the Fisher geodesics, k-means seed s=1..(n-1) on the spectral embedding (seed 0 = `fisher`)
  es_<s>   the same for Euclid (optional, --spectral-metrics fisher,euclid)

Two commands:
  labels   cheap-ish: edge weights + geodesics + one eigendecomposition per metric, then every seed's labels.
           Writes stage2_dir/<name>/labels.npy and stage2_dir/seeds_meta.json. Resumable.
  experts  builds the experts of the next --round-size partitions that have labels but neither experts nor results,
           in ONE streaming pass over the Jbar files (fp32 sums on the GPU). The scoring job deletes them afterwards,
           so peak disk is round-size x 0.5 GB. Prints REMAINING=<n> on the last line.
"""
import argparse, json, sys, time, types
from pathlib import Path
import numpy as np
import torch
from scipy.sparse import csgraph

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage2_worker as S2
import stage2b_controls as S2B

PFX = {"fisher": "fs", "euclid": "es"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


@torch.no_grad()
def spectral_embedding(D, q, K):
    """Same construction as stage2_worker.spectral, but returns the row-normalised embedding so the k-means seed can vary."""
    Wm, sig = S2.affinity(D, q)
    deg = Wm.sum(1).double()
    if (deg <= 0).any():
        raise ValueError("zero-degree node in the affinity matrix")
    dinv = deg.rsqrt()
    M = Wm.double() * dinv[:, None] * dinv[None, :]
    del Wm
    M = 0.5 * (M + M.T)
    ev, V = torch.linalg.eigh(M)
    Y = V[:, -K:]
    Y = Y / Y.norm(dim=1, keepdim=True).clamp_min(1e-12)
    out = Y.cpu()
    del M, V, Y
    if D.is_cuda:
        torch.cuda.empty_cache()
    return out


def do_labels(args, root, dev):
    ns = types.SimpleNamespace(out_dir=str(root), fisher_reg=0.0, bc_min=1e-12, bhatt_block=512)
    C, _ = S2.load_common(ns, dev, need_geometry=True)
    nodes = C["nodes"]; N = len(nodes); K = args.n_clusters
    meta_f = root / "seeds_meta.json"
    meta = json.loads(meta_f.read_text()) if meta_f.exists() else {}

    def save(name, lab, info):
        (root / name).mkdir(exist_ok=True)
        np.save(root / name / "labels.npy", lab.astype(np.int64))
        meta[name] = info
        meta_f.write_text(json.dumps(meta, indent=1))

    for s in range(args.km_first_seed, args.km_first_seed + args.n_kmeans):
        name = f"km_{s:02d}"
        if (root / name / "labels.npy").exists():
            continue
        lab, inertia = S2B.kmeans_x(C["X"], K, args.kmeans_inits, args.seed + s, dev)
        save(name, lab, {"kind": "kmeans_on_activations", "seed": s, "inertia": inertia})
        log(f"[{name}] sizes {np.bincount(lab, minlength=K).tolist()}")

    for m in [x for x in args.spectral_metrics.split(",") if x]:
        names = {s: f"{PFX[m]}_{s:02d}" for s in range(1, args.n_spectral_seeds)}
        if all((root / n / "labels.npy").exists() for n in names.values()):
            continue
        t0 = time.time()
        Ws, winfo = S2.build_weights(ns, m, C, dev)
        ncomp, _ = csgraph.connected_components(Ws, directed=False)
        if ncomp > 1:
            raise RuntimeError(f"{m}: graph has {ncomp} components")
        D, sweeps = S2.geodesic_gpu(Ws, dev, 64, 1_000_000)
        D = 0.5 * (D + D.T)
        log(f"[{m}] edges+geodesics {time.time() - t0:.0f}s")
        Y = spectral_embedding(D, args.q, K)
        del D, Ws
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        ref_f = root / m / "labels.npy"
        lab0, _ = S2.kmeans(Y, K, args.kmeans_inits, args.seed)
        if ref_f.exists():
            a = S2.ari(lab0, np.load(ref_f))
            log(f"[{m}] seed {args.seed} reproduces the stored Stage-2 labels: ARI = {a:.4f}" + ("" if a > 0.99 else "   <-- WARNING"))
            meta[f"_repro_ari_{m}"] = a
        for s, name in names.items():
            if (root / name / "labels.npy").exists():
                continue
            lab, inertia = S2.kmeans(Y, K, args.kmeans_inits, args.seed + s)
            save(name, lab, {"kind": f"{m}_spectral_seed", "seed": s, "q": args.q, "inertia": inertia,
                             "ari_vs_stage2": S2.ari(lab, np.load(ref_f)) if ref_f.exists() else None})
            log(f"[{name}] sizes {np.bincount(lab, minlength=K).tolist()}  ARI vs Stage-2 partition "
                f"{meta[name]['ari_vs_stage2']:.3f}")
    log("[LABELS] done")


def do_experts(args, root, dev):
    ns = types.SimpleNamespace(stage1_dir=args.stage1_dir, stage1_world=args.stage1_world, out_dir=str(root))
    meta = json.loads((root / "seeds_meta.json").read_text())
    names = [n for n in meta if not n.startswith("_")]
    res = Path(args.results_dir) / "split"

    def pending(n):
        return not (root / n / "expert_jacobians_fp32.npy").exists() and not (res / n).exists()

    todo = [n for n in names if pending(n)]
    batch = todo[: args.round_size] if args.round_size > 0 else todo
    log(f"[EXPERTS] {len(todo)} partitions pending; building {len(batch)} now")
    if batch:
        C, _ = S2.load_common(ns, dev, need_geometry=False)
        nodes = C["nodes"]; d = C["cfg"]["d"]; K = args.n_clusters
        ns.d_model = d
        base = np.array(np.load(root / "baseline" / "expert_jacobians_fp32.npy", mmap_mode="r")[0], dtype=np.float32)
        per = K * d * d * 4
        bs = max(1, int(args.max_gpu_gb * 1e9 // per))
        for b0 in range(0, len(batch), bs):
            sub = [(n, np.load(root / n / "labels.npy")) for n in batch[b0:b0 + bs]]
            out = S2B.accumulate_multi(ns, nodes, sub, K, dev, base)
            for name, experts, cnt, rel in out:
                if rel > 1e-3:
                    raise RuntimeError(f"{name}: count-weighted experts differ from the global baseline (rel {rel:.2e})")
                np.save(root / name / "expert_jacobians_fp32.npy", experts)
                (root / name / "report.json").write_text(json.dumps({
                    "name": name, "meta": meta.get(name, {}), "experts": {"cluster_counts": cnt.tolist()},
                    "check_weighted_mean_vs_baseline_rel": rel}, indent=1))
                log(f"  saved {name}: sizes {cnt.tolist()} (check {rel:.1e})")
    remaining = len([n for n in names if pending(n)])
    log(f"REMAINING={remaining}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["labels", "experts"])
    ap.add_argument("--stage1-dir", required=True)
    ap.add_argument("--stage1-world", type=int, default=4)
    ap.add_argument("--stage2-dir", required=True)
    ap.add_argument("--results-dir", required=True, help="stage3_controls_out: partitions with results there are not rebuilt")
    ap.add_argument("--n-clusters", type=int, default=8)
    ap.add_argument("--n-kmeans", type=int, default=21)
    ap.add_argument("--km-first-seed", type=int, default=3, help="seeds 0-2 already exist as kmeansx_0..2")
    ap.add_argument("--spectral-metrics", default="fisher")
    ap.add_argument("--n-spectral-seeds", type=int, default=12, help="seeds 0..n-1; seed 0 is the stored Stage-2 partition")
    ap.add_argument("--q", type=int, default=50)
    ap.add_argument("--kmeans-inits", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--round-size", type=int, default=16, help="partitions per Jbar pass (peak disk = round-size x 0.5 GB); 0 = all")
    ap.add_argument("--max-gpu-gb", type=float, default=24.0)
    args = ap.parse_args()
    dev = S2.get_dev()
    root = Path(args.stage2_dir)
    torch.backends.cuda.matmul.allow_tf32 = False
    (do_labels if args.cmd == "labels" else do_experts)(args, root, dev)


if __name__ == "__main__":
    main()
