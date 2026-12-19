#!/usr/bin/env python
"""Build every partition (and its 8 expert Jacobians) for ONE layer, in a single process on ONE GPU.

Needs Stage-2 `prep` to have run (stage2_out/common/*) and the R-LRP files of the layer (Jbar, probabilities).

Partitions written to <stage2-dir>/<name>/{labels.npy, report.json, expert_jacobians_fp32.npy}:
  bhatt_s{0..S-1}, euclid_s{..}, fisher_s{..}   geodesic graph + spectral embedding (computed ONCE per metric);
                                                the seed only changes the k-means on the spectral embedding
  jpp_s{..}      J++ lens clustering: unit-normalise, centre, PCA to 64 dims, k-means (Euclidean), 8 experts
  kmx_s{..}      ablation: k-means directly on the raw centred activations (no unit-norm / PCA)
  rand_s{..}     null: the fisher_s{k} labels randomly permuted (same cluster sizes, no structure)
  baseline/      global average Jacobian [1, d, d]
All experts are accumulated in ONE streaming pass over the Jbar files (the expensive part: ~430 GB read per layer).
Everything is resumable: labels are saved as soon as they exist, experts after each pass.
"""
import argparse, json, sys, time, types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import scipy.sparse as sp
from scipy.sparse import csgraph

HERE = Path(__file__).resolve().parent


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def import_workers(workers_dir):
    for p in (workers_dir, HERE.parent, HERE):
        if p and str(p) not in sys.path and Path(p).is_dir():
            sys.path.insert(0, str(p))
    import stage2_worker as S2          # noqa
    import stage2b_controls as S2B      # noqa
    return S2, S2B


SHORT = {"bhattacharyya": "bhatt", "euclid": "euclid", "fisher": "fisher"}


@torch.no_grad()
def spectral_embedding(S2, D, q, K):
    """Row-normalised top-K eigenvectors of the normalised affinity (same construction as stage2_worker.spectral)."""
    Wm, _ = S2.affinity(D, q)
    deg = Wm.sum(1).double()
    if (deg <= 0).any():
        raise ValueError("zero-degree node in the affinity matrix")
    dinv = deg.rsqrt()
    M = Wm.double() * dinv[:, None] * dinv[None, :]
    del Wm
    M = 0.5 * (M + M.T)
    _, V = torch.linalg.eigh(M)
    Y = V[:, -K:]
    Y = Y / Y.norm(dim=1, keepdim=True).clamp_min(1e-12)
    out = Y.cpu()
    del M, V, Y
    if D.is_cuda:
        torch.cuda.empty_cache()
    return out


@torch.no_grad()
def jpp_features(X, pca_dim):
    """J++ lens clustering space: unit-normalise rows, centre, project on the top `pca_dim` principal directions."""
    Z = X.double()
    Z = Z / Z.norm(dim=1, keepdim=True).clamp_min(1e-12)
    Z = Z - Z.mean(0, keepdim=True)
    C = Z.T @ Z / max(Z.shape[0] - 1, 1)
    ev, V = torch.linalg.eigh(C)
    k = min(pca_dim, Z.shape[1])
    P = V[:, -k:]
    ratio = float(ev[-k:].sum() / ev.sum().clamp_min(1e-30))
    return (Z @ P).float(), ratio


@torch.no_grad()
def accumulate_all(S2, ns, nodes, labelings, K, dev, chunk_tokens=8):
    """labelings: [(name, labels[N])]. One pass over the Jbar files; fp32 GPU sums for all labelings.
    Returns [(name, experts[K,d,d] fp32, counts[K])] and the global mean Jacobian [d,d]."""
    N, d = len(nodes), ns.d_model
    sums = torch.zeros((len(labelings), K, d, d), dtype=torch.float32, device=dev)
    labs = torch.stack([torch.from_numpy(l.astype(np.int64)) for _, l in labelings]).to(dev)
    tasks = []
    for p in np.unique(nodes[:, 0]):
        rows = np.nonzero(nodes[:, 0] == p)[0]
        for r0 in range(0, len(rows), chunk_tokens):
            tasks.append((int(p), rows[r0:r0 + chunk_tokens]))

    def read(task):
        p, rr = task
        Jm = np.load(S2.s1_file(ns, p, "Jbar_by_source.npy"), mmap_mode="r")
        ts = nodes[rr, 1]
        assert (np.diff(ts) == 1).all()
        return np.array(Jm[ts[0]:ts[-1] + 1])

    t0 = time.time()
    ahead = 3
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(read, t) for t in tasks[:ahead]]
        for i, task in enumerate(tasks):
            arr = futs[i].result()
            if i + ahead < len(tasks):
                futs.append(ex.submit(read, tasks[i + ahead]))
            futs[i] = None
            rr_t = torch.from_numpy(task[1].astype(np.int64)).to(dev)
            x = torch.from_numpy(arr).to(dev).float()
            if not torch.isfinite(x).all():
                raise FloatingPointError(f"non-finite Jbar in prompt {task[0]}")
            for l in range(len(labelings)):
                sums[l].index_add_(0, labs[l][rr_t], x)
            del x, arr
            if i % 200 == 0:
                log(f"  experts: block {i}/{len(tasks)} ({time.time() - t0:.0f}s)")
    totals = sums.sum(1) / N                                           # [L,d,d]: every labeling must give the same global mean
    ref = totals[0]
    worst = max(float((totals[l] - ref).norm() / ref.norm().clamp_min(1e-30)) for l in range(len(labelings)))
    if worst > 1e-3:
        raise RuntimeError(f"labelings disagree on the global mean Jacobian (rel {worst:.2e}); a Jbar read was inconsistent")
    out = []
    for l, (name, lab) in enumerate(labelings):
        cnt = np.bincount(lab, minlength=K)
        e = (sums[l] / torch.from_numpy(np.maximum(cnt, 1)).to(dev).float()[:, None, None]).cpu().numpy()
        out.append((name, e, cnt))
    base = ref.cpu().numpy()
    del sums
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return out, base, worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1-dir", required=True)
    ap.add_argument("--stage1-world", type=int, default=4)
    ap.add_argument("--stage2-dir", required=True)
    ap.add_argument("--workers-dir", default=None, help="directory holding stage2_worker.py / stage2b_controls.py")
    ap.add_argument("--n-clusters", type=int, default=8)
    ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument("--metrics", default="bhattacharyya,euclid,fisher")
    ap.add_argument("--extras", default="jpp,kmx,rand", help="comma list of {jpp,kmx,rand}")
    ap.add_argument("--q", type=int, default=50)
    ap.add_argument("--pca-dim", type=int, default=64)
    ap.add_argument("--kmeans-inits", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--verify-dijkstra", type=int, default=4)
    ap.add_argument("--max-gpu-gb", type=float, default=24.0, help="GPU memory for the expert sums of one Jbar pass")
    ap.add_argument("--no-experts", action="store_true", help="labels only")
    args = ap.parse_args()

    S2, S2B = import_workers(args.workers_dir)
    dev = S2.get_dev()
    torch.backends.cuda.matmul.allow_tf32 = False
    root = Path(args.stage2_dir)
    ns = types.SimpleNamespace(out_dir=str(root), fisher_reg=0.0, bc_min=1e-12, bhatt_block=512,
                               stage1_dir=args.stage1_dir, stage1_world=args.stage1_world)
    C, _ = S2.load_common(ns, dev, need_geometry=True)
    nodes = C["nodes"]; N = len(nodes); K = args.n_clusters; S = args.n_seeds
    ns.d_model = C["cfg"]["d"]
    log(f"[PART] N={N} d={ns.d_model} K={K} seeds={S} device={dev}")
    meta_f = root / "partitions_meta.json"
    meta = json.loads(meta_f.read_text()) if meta_f.exists() else {}

    def have(name):
        return (root / name / "labels.npy").exists()

    def save(name, lab, info):
        (root / name).mkdir(parents=True, exist_ok=True)
        np.save(root / name / "labels.npy", lab.astype(np.int64))
        meta[name] = info
        meta_f.write_text(json.dumps(meta, indent=1))
        log(f"  [{name}] sizes {np.bincount(lab, minlength=K).tolist()}")

    # ---------------- spectral partitions on the three geodesic metrics ----------------
    for metric in [m for m in args.metrics.split(",") if m]:
        names = [f"{SHORT[metric]}_s{s}" for s in range(S)]
        if all(have(n) for n in names):
            continue
        t0 = time.time()
        Ws, winfo = S2.build_weights(ns, metric, C, dev)
        ncomp, _ = csgraph.connected_components(Ws, directed=False)
        if ncomp > 1:
            raise RuntimeError(f"{metric}: union graph has {ncomp} components")
        D, sweeps = S2.geodesic_gpu(Ws, dev, 64, 1_000_000)
        D = 0.5 * (D + D.T)
        nv = min(args.verify_dijkstra, N)
        if nv:
            src = np.random.default_rng(0).choice(N, nv, replace=False)
            ref = csgraph.dijkstra(Ws.astype(np.float64), directed=False, indices=src)
            got = D[torch.from_numpy(src).to(dev)].double().cpu().numpy()
            rel = float(np.abs(got - ref).max() / max(np.abs(ref).max(), 1e-30))
            log(f"[{metric}] geodesics vs scipy Dijkstra: max rel err {rel:.2e}")
            if rel > 1e-3:
                raise RuntimeError(f"{metric}: GPU geodesics disagree with Dijkstra (rel {rel:.2e})")
        log(f"[{metric}] edges + geodesics {time.time() - t0:.0f}s ({sweeps} sweeps)")
        Y = spectral_embedding(S2, D, args.q, K)
        del D, Ws
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        for s, name in enumerate(names):
            if have(name):
                continue
            lab, inertia = S2.kmeans(Y, K, args.kmeans_inits, args.seed + s)
            save(name, lab, {"kind": f"{metric}_spectral", "seed": s, "q": args.q, "inertia": inertia})

    extras = [x for x in args.extras.split(",") if x]
    if "jpp" in extras and not all(have(f"jpp_s{s}") for s in range(S)):
        Z, ratio = jpp_features(C["X"], args.pca_dim)
        log(f"[jpp] PCA-{args.pca_dim} keeps {ratio:.3f} of the variance of the unit-normalised activations")
        for s in range(S):
            if not have(f"jpp_s{s}"):
                lab, inertia = S2B.kmeans_x(Z, K, args.kmeans_inits, args.seed + s, dev)
                save(f"jpp_s{s}", lab, {"kind": "jpp_kmeans_pca", "seed": s, "pca_dim": args.pca_dim,
                                        "pca_variance_kept": ratio, "inertia": inertia})
        del Z
    if "kmx" in extras:
        for s in range(S):
            if not have(f"kmx_s{s}"):
                lab, inertia = S2B.kmeans_x(C["X"], K, args.kmeans_inits, args.seed + s, dev)
                save(f"kmx_s{s}", lab, {"kind": "kmeans_raw_activations", "seed": s, "inertia": inertia})
    if "rand" in extras:
        src_prefix = "fisher" if have("fisher_s0") else ("jpp" if have("jpp_s0") else None)
        for s in range(S):
            if src_prefix and not have(f"rand_s{s}"):
                lab = np.load(root / f"{src_prefix}_s{s}" / "labels.npy")
                perm = np.random.default_rng(10_000 + s).permutation(len(lab))
                save(f"rand_s{s}", lab[perm], {"kind": f"random_permutation_of_{src_prefix}", "seed": s})

    # ---------------- partition-structure diagnostics (labels only, cheap) ----------------
    names = sorted(n for n in meta if not n.startswith("_"))
    firsts = [n for n in names if n.endswith("_s0")]
    labs = {n: np.load(root / n / "labels.npy") for n in names}
    diag = {"ari_between_methods_seed0": {a: {b: S2.ari(labs[a], labs[b]) for b in firsts} for a in firsts},
            "ari_between_seeds": {}, "cluster_entropy_bits": {}}
    for pre in sorted({n.rsplit("_s", 1)[0] for n in names}):
        ls = [labs[n] for n in names if n.startswith(pre + "_s")]
        if len(ls) > 1:
            v = [S2.ari(ls[i], ls[j]) for i in range(len(ls)) for j in range(i + 1, len(ls))]
            diag["ari_between_seeds"][pre] = {"mean": float(np.mean(v)), "min": float(np.min(v))}
    for n in names:
        p = np.bincount(labs[n], minlength=K) / N
        p = p[p > 0]
        diag["cluster_entropy_bits"][n] = float(-(p * np.log2(p)).sum())
    (root / "partition_diagnostics.json").write_text(json.dumps(diag, indent=1))

    if args.no_experts:
        log("[PART] labels done (experts skipped)")
        return

    # ---------------- experts: one pass over the Jbar files ----------------
    todo = [n for n in names if not (root / n / "expert_jacobians_fp32.npy").exists()]
    need_base = not (root / "baseline" / "expert_jacobians_fp32.npy").exists()
    if not todo and not need_base:
        log("[EXPERTS] nothing to do")
    else:
        d = ns.d_model
        per = K * d * d * 4
        bs = max(1, int(args.max_gpu_gb * 1e9 // per))
        if not todo:                                   # only the baseline is missing: reuse a single labeling
            todo = names[:1]
        for b0 in range(0, len(todo), bs):
            batch = todo[b0:b0 + bs]
            out, base, worst = accumulate_all(S2, ns, nodes, [(n, labs[n]) for n in batch], K, dev)
            for name, e, cnt in out:
                np.save(root / name / "expert_jacobians_fp32.npy", e)
                (root / name / "report.json").write_text(json.dumps({
                    "name": name, "meta": meta.get(name, {}), "experts": {"cluster_counts": cnt.tolist()},
                    "global_mean_consistency_rel": worst}, indent=1))
                log(f"  saved {name}: counts {cnt.tolist()}")
            if need_base:
                (root / "baseline").mkdir(exist_ok=True)
                np.save(root / "baseline" / "expert_jacobians_fp32.npy", base[None].astype(np.float32))
                (root / "baseline" / "report.json").write_text(json.dumps({"name": "baseline", "experts": {"cluster_counts": [N]}}))
                need_base = False
    log("[PART] done")


if __name__ == "__main__":
    main()
