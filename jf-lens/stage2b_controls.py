#!/usr/bin/env python
"""Stage 2b: control partitions + their expert Jacobians (same format as Stage 2, one dir per partition).

Purpose: separate "learning 8 weights over experts" from "the experts come from geodesic-geometry clusters".
Every control produces `stage2_dir/<name>/{labels.npy, expert_jacobians_fp32.npy, report.json}`, so Stage 3 can score it
with the identical weight-learning and evaluation code.

Controls
  rand_<metric>_<rr>   permutation of the <metric> labels (same cluster sizes, structure destroyed). Null distribution.
  kmeansx_<s>          Lloyd k-means (k-means++ init) on the raw activations x_i (the space used for the kNN graph).
  ambient              spectral clustering on the SAME kNN graph with ambient-L2 edge weights ||x_i-x_j|| (Isomap-style).
  hop                  spectral clustering on the SAME kNN graph with unit weights (topology only).
  qsweep_<metric>_q<q> the labels Stage 2 already saved for the other local-scale ranks q (robustness).
  position, prompt     8 equal-frequency bins of token position / 8 groups of prompts (trivial-structure controls).
All experts are accumulated in ONE streaming pass over the Jbar files per GPU-memory batch (fp32 sums on the GPU; the
sum of count-weighted experts is checked against the Stage-2 global baseline).
"""
import argparse, glob, json, os, re, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage2_worker as S2

REAL = ["bhattacharyya", "fisher", "euclid"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def nmi(a, b):
    a = np.unique(a, return_inverse=True)[1]; b = np.unique(b, return_inverse=True)[1]
    n = len(a)
    ct = np.bincount(a * (b.max() + 1) + b, minlength=(a.max() + 1) * (b.max() + 1)).reshape(a.max() + 1, -1).astype(np.float64)
    pa, pb, pab = ct.sum(1) / n, ct.sum(0) / n, ct / n
    nz = pab > 0
    mi = float((pab[nz] * np.log(pab[nz] / (pa[:, None] * pb[None, :])[nz])).sum())
    ha, hb = -float((pa[pa > 0] * np.log(pa[pa > 0])).sum()), -float((pb[pb > 0] * np.log(pb[pb > 0])).sum())
    return mi / max(0.5 * (ha + hb), 1e-12)


@torch.no_grad()
def kmeans_x(X, K, n_init, seed, dev, max_iter=100):
    """k-means++ / Lloyd on the GPU, best of n_init by inertia."""
    X = X.float()
    N = X.shape[0]
    g = torch.Generator(device="cpu").manual_seed(seed)
    best = (float("inf"), None)
    xx = (X * X).sum(1)
    for r in range(n_init):
        idx = [int(torch.randint(N, (1,), generator=g))]
        d2 = (xx - 2 * X @ X[idx[0]] + xx[idx[0]]).clamp_min(0)
        for _ in range(1, K):
            j = int(torch.multinomial((d2 / d2.sum().clamp_min(1e-30)).cpu(), 1, generator=g))
            idx.append(j)
            d2 = torch.minimum(d2, (xx - 2 * X @ X[j] + xx[j]).clamp_min(0))
        C = X[idx].clone()
        lab_prev = None
        for it in range(max_iter):
            dist = (xx[:, None] - 2 * X @ C.T + (C * C).sum(1)[None, :]).clamp_min(0)
            lab = dist.argmin(1)
            if lab_prev is not None and torch.equal(lab, lab_prev):
                break
            lab_prev = lab
            for k in range(K):
                m = lab == k
                C[k] = X[m].mean(0) if m.any() else X[dist.min(1).values.argmax()]
        dist = (xx[:, None] - 2 * X @ C.T + (C * C).sum(1)[None, :]).clamp_min(0)
        lab = dist.argmin(1)
        inertia = float(dist.min(1).values.sum())
        if inertia < best[0]:
            best = (inertia, lab.cpu().numpy())
    return best[1].astype(np.int64), best[0]


@torch.no_grad()
def graph_labels(kind, C, dev, q, K, n_init, seed, geo_src_block=64, geo_edge_chunk=1_000_000):
    nodes, indptr, indices = C["nodes"], C["indptr"], C["indices"]
    N = len(nodes)
    if kind == "hop":
        wn = np.ones(len(indices), np.float32)
    elif kind == "ambient":
        X = C["X"]
        src = torch.from_numpy(np.repeat(np.arange(N), np.diff(indptr)).astype(np.int64))
        dst = torch.from_numpy(indices.astype(np.int64))
        wn = np.empty(len(indices), np.float32)
        for s in range(0, len(indices), 50_000):
            wn[s:s + 50_000] = (X[src[s:s + 50_000].to(dev)] - X[dst[s:s + 50_000].to(dev)]).norm(dim=1).cpu().numpy()
        wn = np.maximum(wn, S2.W_FLOOR)
    else:
        raise ValueError(kind)
    Wd = sp.csr_matrix((wn, indices, indptr), shape=(N, N))
    Ws = (0.5 * (Wd + Wd.T)).tocsr(); Ws.sort_indices()
    assert np.array_equal(Ws.indptr, indptr), "symmetrised pattern changed"
    D, sweeps = S2.geodesic_gpu(Ws, dev, geo_src_block, geo_edge_chunk)
    D = 0.5 * (D + D.T)
    assert torch.isfinite(D).all(), "disconnected graph"
    lab, info = S2.spectral(D, q, K, n_init, seed, dev)
    info.update({"kind": kind, "geodesic_sweeps": sweeps})
    del D
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return lab, info


@torch.no_grad()
def accumulate_multi(args, nodes, labelings, K, dev, base_expert, chunk_tokens=8):
    """labelings: list of (name, labels[N]). One pass over the Jbar files, fp32 sums for all labelings at once."""
    N, d = len(nodes), args.d_model
    sums = torch.zeros((len(labelings), K, d, d), dtype=torch.float32, device=dev)
    labs = torch.stack([torch.from_numpy(l.astype(np.int64)) for _, l in labelings]).to(dev)       # [L, N]
    tasks = []
    for p in np.unique(nodes[:, 0]):
        rows = np.nonzero(nodes[:, 0] == p)[0]
        for r0 in range(0, len(rows), chunk_tokens):
            tasks.append((int(p), rows[r0:r0 + chunk_tokens]))

    def read(task):
        p, rr = task
        Jm = np.load(S2.s1_file(args, p, "Jbar_by_source.npy"), mmap_mode="r")
        ts = nodes[rr, 1]
        assert (np.diff(ts) == 1).all()
        return np.array(Jm[ts[0]:ts[-1] + 1])

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(read, t) for t in tasks[:3]]
        for i, task in enumerate(tasks):
            arr = futs[i].result()
            if i + 3 < len(tasks):
                futs.append(ex.submit(read, tasks[i + 3]))
            futs[i] = None
            rr = task[1]
            x = torch.from_numpy(arr).to(dev).float()
            if not torch.isfinite(x).all():
                raise FloatingPointError(f"non-finite Jbar in prompt {task[0]}")
            rr_t = torch.from_numpy(rr.astype(np.int64)).to(dev)
            for l in range(len(labelings)):
                sums[l].index_add_(0, labs[l][rr_t], x)
            del x, arr
            if i % 100 == 0:
                log(f"  experts: block {i}/{len(tasks)} ({time.time() - t0:.0f}s)")
    out = []
    base = torch.from_numpy(base_expert).to(dev).float()
    for l, (name, lab) in enumerate(labelings):
        cnt = np.bincount(lab, minlength=K)
        tot = sums[l].sum(0) / N
        rel = float((tot - base).norm() / base.norm().clamp_min(1e-30))
        experts = (sums[l] / torch.from_numpy(np.maximum(cnt, 1)).to(dev).float()[:, None, None]).cpu().numpy()
        out.append((name, experts, cnt, rel))
    del sums
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1-dir", required=True)
    ap.add_argument("--stage1-world", type=int, default=4)
    ap.add_argument("--stage2-dir", required=True)
    ap.add_argument("--n-prompts", type=int, default=100)
    ap.add_argument("--n-clusters", type=int, default=8)
    ap.add_argument("--n-random", type=int, default=20, help="random matched-size partitions per real metric")
    ap.add_argument("--kmeans-seeds", type=int, default=3)
    ap.add_argument("--graph-controls", default="ambient,hop")
    ap.add_argument("--q", type=int, default=50)
    ap.add_argument("--kmeans-inits", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-gpu-gb", type=float, default=20.0, help="GPU memory for expert sums per pass")
    ap.add_argument("--labels-only", action="store_true", help="build/save labels and diagnostics, skip the Jbar pass")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    dev = S2.get_dev()
    root = Path(args.stage2_dir)
    args.out_dir = str(root)
    (root / "done_controls").unlink(missing_ok=True)      # a stale marker must not let step 2 start while this run is still working
    K = args.n_clusters
    C, _ = S2.load_common(args, dev, need_geometry=True)
    nodes = C["nodes"]; N = len(nodes); args.d_model = C["cfg"]["d"]
    log(f"[CTRL] N={N} d={args.d_model} device={dev}")
    real = {m: np.load(root / m / "labels.npy") for m in REAL}
    labelings, meta = {}, {}

    for mi, m in enumerate(REAL):
        for r in range(args.n_random):
            labelings[f"rand_{m}_{r:02d}"] = np.random.default_rng(10_000 * (mi + 1) + r).permutation(real[m])
            meta[f"rand_{m}_{r:02d}"] = {"kind": "random_permutation", "matches": m}
        main_q = json.loads((root / m / "report.json").read_text())["args"]["q"].split(",")[0]
        for f in sorted(glob.glob(str(root / m / "labels_q*.npy"))):
            q = re.search(r"labels_q(\d+)\.npy", f).group(1)
            if q != main_q:
                labelings[f"qsweep_{m}_q{q}"] = np.load(f); meta[f"qsweep_{m}_q{q}"] = {"kind": "q_sweep", "metric": m, "q": int(q)}
    t = nodes[:, 1]
    edges = np.quantile(t, np.linspace(0, 1, K + 1)[1:-1])
    labelings["position"] = np.digitize(t, edges).astype(np.int64); meta["position"] = {"kind": "token_position_bins"}
    labelings["prompt"] = (nodes[:, 0].astype(np.int64) * K // args.n_prompts); meta["prompt"] = {"kind": "prompt_groups"}

    for s in range(args.kmeans_seeds):
        nm = f"kmeansx_{s}"
        if (root / nm / "labels.npy").exists() and not args.force:
            labelings[nm] = np.load(root / nm / "labels.npy"); meta[nm] = {"kind": "kmeans_on_activations", "seed": s}; continue
        lab, inertia = kmeans_x(C["X"], K, args.kmeans_inits, args.seed + s, dev)
        labelings[nm] = lab; meta[nm] = {"kind": "kmeans_on_activations", "seed": s, "inertia": inertia}
        log(f"[KMEANS-X seed {s}] sizes {np.bincount(lab, minlength=K).tolist()}")
    for kind in [x for x in args.graph_controls.split(",") if x]:
        if (root / kind / "labels.npy").exists() and not args.force:
            labelings[kind] = np.load(root / kind / "labels.npy"); meta[kind] = {"kind": f"{kind}_graph_spectral"}; continue
        lab, info = graph_labels(kind, C, dev, args.q, K, args.kmeans_inits, args.seed)
        labelings[kind] = lab; meta[kind] = {"kind": f"{kind}_graph_spectral", **{k: v for k, v in info.items() if k != "kind"}}
        log(f"[{kind.upper()}] sizes {info['cluster_sizes']}")

    # diagnostics on all partitions
    ref = {"prompt_id": nodes[:, 0], "position_bin": labelings["position"]}
    diag = {}
    for nm, lab in labelings.items():
        diag[nm] = {"sizes": np.bincount(lab, minlength=K).tolist(),
                    "nmi_prompt": nmi(lab, ref["prompt_id"]), "nmi_position": nmi(lab, ref["position_bin"]),
                    "ari_vs": {m: S2.ari(lab, real[m]) for m in REAL}}
    for m in REAL:
        diag[m] = {"sizes": np.bincount(real[m], minlength=K).tolist(), "nmi_prompt": nmi(real[m], ref["prompt_id"]),
                   "nmi_position": nmi(real[m], ref["position_bin"]),
                   "ari_vs": {k: S2.ari(real[m], real[k]) for k in REAL}}
    for nm, lab in labelings.items():
        (root / nm).mkdir(exist_ok=True)
        np.save(root / nm / "labels.npy", lab)
    (root / "controls_diagnostics.json").write_text(json.dumps({"partitions": diag, "meta": meta}, indent=1))
    log(f"[CTRL] {len(labelings)} labelings saved; diagnostics -> controls_diagnostics.json")
    for nm in ["prompt", "position", "kmeansx_0", "ambient", "hop"]:
        if nm in diag:
            log(f"  {nm:10s} NMI(prompt)={diag[nm]['nmi_prompt']:.3f} NMI(position)={diag[nm]['nmi_position']:.3f} ARI vs fisher={diag[nm]['ari_vs']['fisher']:.3f}")
    for m in REAL:
        log(f"  {m:13s} NMI(prompt)={diag[m]['nmi_prompt']:.3f} NMI(position)={diag[m]['nmi_position']:.3f}")
    if args.labels_only:
        return

    todo = [(nm, lab) for nm, lab in labelings.items()
            if args.force or not (root / nm / "expert_jacobians_fp32.npy").exists()]
    log(f"[CTRL] {len(todo)} partitions need experts")
    per = K * args.d_model * args.d_model * 4
    bs = max(1, int(args.max_gpu_gb * 1e9 // per))
    base = np.load(root / "baseline" / "expert_jacobians_fp32.npy", mmap_mode="r")[0]
    base = np.array(base, dtype=np.float32)
    for b0 in range(0, len(todo), bs):
        batch = todo[b0:b0 + bs]
        log(f"[CTRL] pass {b0 // bs + 1}/{(len(todo) + bs - 1) // bs}: {len(batch)} partitions")
        res = accumulate_multi(args, nodes, batch, K, dev, base)
        for name, experts, cnt, rel in res:
            if rel > 1e-3:
                raise RuntimeError(f"{name}: count-weighted experts differ from the global baseline (rel {rel:.2e})")
            np.save(root / name / "expert_jacobians_fp32.npy", experts)
            (root / name / "report.json").write_text(json.dumps({
                "name": name, "meta": meta.get(name, {}), "experts": {"cluster_counts": cnt.tolist()},
                "check_weighted_mean_vs_baseline_rel": rel}, indent=1))
            log(f"  saved {name}: sizes {cnt.tolist()} (weighted-mean check {rel:.1e})")
    (root / "done_controls").write_text(time.strftime("%F %T"))
    log("[CTRL] done")


if __name__ == "__main__":
    main()
