#!/usr/bin/env python
"""Stage 2: geodesic graphs, spectral clustering, expert Jacobians (see stage2_clustering_methodology.tex).

Sub-commands
  prep    one task : check Stage-1 outputs, build the node table, load activations / tangent bases / Fisher
                     matrices, build ONE common union-kNN topology (shared by all three metrics).
  run     4 tasks  : rank r handles one metric (0 bhattacharyya, 1 fisher, 2 euclid, 3 baseline):
                     edge weights -> all-pairs geodesics -> local-scale Gaussian affinity -> normalised
                     spectral clustering -> streamed expert Jacobians (one pass over all Jbar files).
  report  one task : cross-metric summary (cluster sizes, ARI between partitions, variance explained, checks).

Node set: all (prompt, token) pairs with token >= --skip-first (default 1). Token 0 is the attention sink and
Stage 1 skipped it as a source (its Jbar is zeros, its Fisher is zeros), so it cannot be a node.
Expert measure: arithmetic mean of Jbar over the nodes of a cluster (token-weighted, as specified).
Fidelity measure (declared here): fraction of the Frobenius sum of squares of {Jbar_i} about the global mean that is
removed by replacing every Jbar_i by its cluster expert,  R2 = 1 - sum_c SS_within(c) / SS_total.
"""
import argparse, json, os, sys, time, warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import scipy.sparse as sp
from scipy.sparse import csgraph

METRICS = ["bhattacharyya", "fisher", "euclid", "baseline"]       # rank 0..3
W_FLOOR = 1e-12                                                   # explicit-zero guard for edge weights


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def get_dev():
    return torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")


def s1_file(args, p, kind):
    return Path(args.stage1_dir) / f"node_{p % args.stage1_world}" / f"prompt_{p:04d}_{kind}"


def common_dir(args):
    return Path(args.out_dir) / "common"


# =============================================================================================
# prep
# =============================================================================================
@torch.no_grad()
def knn_graph(X, k, metric, group, exclude_same_prompt, chunk=512):
    """Exact kNN (fp32, no TF32). Returns idx [N,k] and the exact squared distances of those neighbours."""
    N = X.shape[0]
    Z = X if metric == "l2" else X / X.norm(dim=1, keepdim=True).clamp_min(1e-12)
    zn = (Z * Z).sum(1)
    I = torch.empty((N, k), dtype=torch.int64, device=X.device)
    D2 = torch.empty((N, k), dtype=torch.float32, device=X.device)
    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        d2 = zn[None, :] - 2.0 * (Z[s:e] @ Z.T) + zn[s:e, None]
        d2.clamp_(min=0)
        d2[torch.arange(e - s, device=X.device), torch.arange(s, e, device=X.device)] = float("inf")
        if exclude_same_prompt:
            d2.masked_fill_(group[s:e, None] == group[None, :], float("inf"))
        dv, iv = torch.topk(d2, k, dim=1, largest=False)
        if not torch.isfinite(dv).all():
            raise ValueError("k is larger than the number of admissible neighbours")
        I[s:e] = iv
        diff = Z[s:e, None, :] - Z[iv]            # exact squared distance of the chosen neighbours
        D2[s:e] = (diff * diff).sum(-1)
    return I, D2


def prep(args):
    dev = get_dev()
    out = common_dir(args); out.mkdir(parents=True, exist_ok=True)
    P, T, skip = args.n_prompts, args.tokens, args.skip_first
    log(f"[PREP] device={dev} prompts={P} tokens={T} skip_first={skip}")

    missing = [str(s1_file(args, p, kind)) for p in range(P)
               for kind in ("metadata.json", "Fisher_by_source.pt", "probabilities.npy", "Jbar_by_source.npy")
               if not s1_file(args, p, kind).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} Stage-1 files missing, e.g. {missing[:3]}")

    meta = json.loads((Path(args.geometry_dir) / "activations" / "activation_meta.json").read_text())
    L, Tg = meta["layer_idx"], meta["tokens_per_prompt"]
    assert Tg == T, (Tg, T)
    nq, D = meta["query_shape"]
    Xmm = np.memmap(Path(args.geometry_dir) / "activations" / f"query_layer{L}.f16.mmap", mode="r",
                    dtype=np.float16, shape=(nq, D))

    nodes, Xl, Bl, Gl, ml = [], [], [], [], []
    for p in range(P):
        tb = torch.load(Path(args.geometry_dir) / "tangent_bases" / f"prompt_{p:04d}_layer{L}.pt",
                        map_location="cpu", weights_only=False)
        basis = tb["basis"]                                          # [T, D, m] fp16
        fz = torch.load(s1_file(args, p, "Fisher_by_source.pt"), map_location="cpu", weights_only=False)
        G = fz["G_by_source"].float()                                # [T, m, m]
        assert basis.shape[0] == T and basis.shape[1] == D, (p, tuple(basis.shape))
        assert G.shape[0] == T and G.shape[1] == G.shape[2] == basis.shape[2], (p, tuple(G.shape), tuple(basis.shape))
        meta1 = json.loads(s1_file(args, p, "metadata.json").read_text())
        assert meta1["prompt_index"] == p and meta1["seq_len"] == T
        Jm = np.load(s1_file(args, p, "Jbar_by_source.npy"), mmap_mode="r")
        assert Jm.shape == (T, D, D) and Jm.dtype == np.float16, (p, Jm.shape, Jm.dtype)
        if skip < T and not np.isfinite(np.asarray(Jm[skip], dtype=np.float32)).all():
            raise ValueError(f"prompt {p}: non-finite Jbar at source {skip}")
        ts = np.arange(skip, T)
        if not torch.isfinite(G[skip:]).all():
            raise ValueError(f"prompt {p}: non-finite Fisher")
        nodes.append(np.stack([np.full(len(ts), p), ts], 1))
        Xl.append(np.asarray(Xmm[p * T + skip:(p + 1) * T], dtype=np.float32))
        Bl.append(basis[skip:].numpy()); Gl.append(G[skip:].numpy()); ml.append(basis.shape[2])
        if p % 20 == 0:
            log(f"  loaded prompt {p}/{P}")
    nodes = np.concatenate(nodes).astype(np.int32)
    N = len(nodes)
    X = np.concatenate(Xl)
    mmax = max(ml)
    B = np.zeros((N, D, mmax), np.float16); G = np.zeros((N, mmax, mmax), np.float32)
    m_node = np.zeros(N, np.int32)
    o = 0
    for b_, g_, m_ in zip(Bl, Gl, ml):
        n = b_.shape[0]
        B[o:o + n, :, :m_] = b_; G[o:o + n, :m_, :m_] = g_; m_node[o:o + n] = m_; o += n
    del Bl, Gl, Xl
    log(f"[PREP] N={N} nodes, d={D}, m per prompt: min={min(ml)} max={mmax}")
    sym = float(np.abs(G - G.transpose(0, 2, 1)).max())
    tr = np.trace(G, axis1=1, axis2=2)
    if (tr <= 0).any():
        raise ValueError(f"{int((tr <= 0).sum())} nodes have a non-positive Fisher trace")
    log(f"[PREP] Fisher: max asymmetry {sym:.2e}, trace min/median/max {tr.min():.3g}/{np.median(tr):.3g}/{tr.max():.3g}")

    Xt = torch.from_numpy(X).to(dev)
    group = torch.from_numpy(nodes[:, 0].astype(np.int64)).to(dev)
    k = args.k
    if k >= N - 1:
        raise ValueError(f"k={k} must be < N-1={N - 1}")
    I, D2 = knn_graph(Xt, k, args.knn_metric, group, args.exclude_same_prompt)
    n_dup = int((D2 < 1e-10).sum().item())
    log(f"[PREP] kNN done (metric={args.knn_metric}, exclude_same_prompt={args.exclude_same_prompt}); "
        f"near-duplicate neighbour pairs (d2<1e-10): {n_dup}")
    I = I.cpu().numpy()
    rows = np.repeat(np.arange(N), k)
    A = sp.csr_matrix((np.ones(N * k, np.float32), (rows, I.reshape(-1))), shape=(N, N))
    U = A.maximum(A.T).tocsr(); U.sort_indices()
    ncomp, lab = csgraph.connected_components(U, directed=False)
    sizes = np.bincount(lab)
    deg = np.diff(U.indptr)
    log(f"[PREP] union graph: {U.nnz // 2} undirected edges, degree min/median/max {deg.min()}/{int(np.median(deg))}/{deg.max()}, "
        f"connected components {ncomp} (sizes {sorted(sizes.tolist(), reverse=True)[:5]})")

    np.save(out / "nodes.npy", nodes); np.save(out / "X_f32.npy", X); np.save(out / "B_f16.npy", B)
    np.save(out / "G_f32.npy", G); np.save(out / "m_node.npy", m_node)
    np.save(out / "indptr.npy", U.indptr.astype(np.int64)); np.save(out / "indices.npy", U.indices.astype(np.int64))
    np.save(out / "knn_idx.npy", I.astype(np.int32))
    (out / "common_config.json").write_text(json.dumps({
        "N": N, "d": int(D), "k": k, "knn_metric": args.knn_metric, "exclude_same_prompt": args.exclude_same_prompt,
        "symmetrisation": "union", "n_prompts": P, "tokens": T, "skip_first": skip, "layer": L, "m_max": mmax,
        "m_per_prompt_min": int(min(ml)), "near_duplicate_pairs": n_dup, "union_edges": int(U.nnz // 2),
        "components": int(ncomp), "component_sizes_top": sorted(sizes.tolist(), reverse=True)[:10],
        "fisher_max_asymmetry": sym, "activation_note": "centred fp16 activations from the geometry stage"}, indent=1))
    (Path(args.out_dir) / "done_prep").write_text(time.strftime("%F %T"))
    log("[PREP] done")


def load_common(args, dev, need_geometry=True):
    c = common_dir(args)
    cfg = json.loads((c / "common_config.json").read_text())
    nodes = np.load(c / "nodes.npy")
    indptr, indices = np.load(c / "indptr.npy"), np.load(c / "indices.npy")
    out = {"cfg": cfg, "nodes": nodes, "indptr": indptr, "indices": indices}
    if need_geometry:
        out["X"] = torch.from_numpy(np.load(c / "X_f32.npy")).to(dev)
        out["m_node"] = np.load(c / "m_node.npy")
    return out, c


# =============================================================================================
# edge weights
# =============================================================================================
@torch.no_grad()
def directed_scores(kind, X, B, G, indptr, indices_t, dev):
    """s[e] for every directed edge e = (i -> j) of the symmetric union graph (CSR order):
       euclid: ||Q_i (x_j - x_i)||      fisher: sqrt((Q_i dx)^T G_i (Q_i dx)).
       B [N,d,m] fp16 (columns = Q_i^T), G [N,m,m] fp32 (already regularised)."""
    N = X.shape[0]
    s = torch.empty(len(indices_t), dtype=torch.float64, device=dev)
    minrel = torch.zeros(N, dtype=torch.float64, device=dev)
    for i in range(N):
        a, b = int(indptr[i]), int(indptr[i + 1])
        v = (X[indices_t[a:b]] - X[i]) @ B[i].float()                  # [deg, m]
        if kind == "euclid":
            s[a:b] = v.norm(dim=1).double()
        else:
            Gi = G[i]
            q = ((v @ Gi) * v).sum(1).double()
            scale = (v * v).sum(1).double() * torch.trace(Gi).double() + 1e-300
            minrel[i] = (q / scale).min()
            s[a:b] = q.clamp_min(0).sqrt()
        if i % 2000 == 0:
            log(f"  {kind} edge scores: node {i}/{N}")
    return s, minrel


@torch.no_grad()
def bhattacharyya_edges(args, nodes, indptr, indices_t, dev):
    N = len(nodes)
    prompts = np.unique(nodes[:, 0])
    V = np.load(s1_file(args, int(prompts[0]), "probabilities.npy"), mmap_mode="r").shape[1]
    log(f"[BHATT] building sqrt(P): {N} x {V} fp32 = {N * V * 4 / 2**30:.1f} GiB on {dev}")
    S = torch.empty((N, V), dtype=torch.float32, device=dev)
    for p in prompts:
        rows = np.nonzero(nodes[:, 0] == p)[0]
        ts = nodes[rows, 1]
        Pm = np.load(s1_file(args, int(p), "probabilities.npy"), mmap_mode="r")
        arr = torch.from_numpy(np.ascontiguousarray(Pm[ts], dtype=np.float32)).to(dev)
        if not torch.isfinite(arr).all() or (arr < 0).any():
            raise ValueError(f"prompt {p}: invalid probabilities")
        rs = arr.double().sum(1)
        if (rs - 1).abs().max() > 1e-3:
            raise ValueError(f"prompt {p}: probability rows do not sum to 1 (max err {(rs - 1).abs().max().item():.3g})")
        S[int(rows[0]):int(rows[-1]) + 1] = arr.sqrt_()
    w = torch.empty(len(indices_t), dtype=torch.float64, device=dev)
    n_clamped = 0
    blk = args.bhatt_block
    for s in range(0, N, blk):
        e = min(s + blk, N)
        M = S[s:e] @ S.T                                               # BC for a block of rows against all nodes
        a, b = int(indptr[s]), int(indptr[e])
        counts = torch.from_numpy(np.diff(indptr[s:e + 1]).astype(np.int64)).to(dev)
        rloc = torch.repeat_interleave(torch.arange(e - s, device=dev), counts)
        bc = M[rloc, indices_t[a:b]].double()
        n_clamped += int(((bc < args.bc_min) | (bc > 1.0)).sum().item())
        w[a:b] = -torch.log(bc.clamp(min=args.bc_min, max=1.0))
        if (s // blk) % 5 == 0:
            log(f"  bhattacharyya: rows {e}/{N}")
    del S
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return w, n_clamped


def build_weights(args, metric, C, dev):
    nodes, indptr, indices = C["nodes"], C["indptr"], C["indices"]
    N = len(nodes)
    indices_t = torch.from_numpy(indices).to(dev)
    info = {}
    if metric == "bhattacharyya":
        w, ncl = bhattacharyya_edges(args, nodes, indptr, indices_t, dev)
        info["bc_clamp_min"] = args.bc_min; info["bc_clamped_values"] = ncl
    else:
        c = common_dir(args)
        B = torch.from_numpy(np.load(c / "B_f16.npy")).to(dev)
        G = torch.from_numpy(np.load(c / "G_f32.npy")).to(dev)
        if metric == "fisher" and args.fisher_reg > 0:
            m = torch.from_numpy(C["m_node"].astype(np.int64)).to(dev)
            tr = torch.diagonal(G, dim1=1, dim2=2).sum(1)
            mask = (torch.arange(G.shape[1], device=dev)[None, :] < m[:, None]).float()
            G = G + (args.fisher_reg * tr / m)[:, None, None] * torch.diag_embed(mask)
            info["fisher_regularisation"] = f"G + {args.fisher_reg} * tr(G)/m * I_m"
        else:
            info["fisher_regularisation"] = "none"
        w, minrel = directed_scores(metric, C["X"], B, G, indptr, indices_t, dev)
        del B, G
        if metric == "fisher":
            worst = float(minrel.min().item())
            info["fisher_quadratic_form_min_relative"] = worst
            info["fisher_nodes_with_negative_form"] = int((minrel < 0).sum().item())
            if worst < -1e-4:
                raise FloatingPointError(f"materially negative Fisher quadratic form (relative {worst:.3g}); data-integrity failure")
    wn = w.cpu().numpy()
    if not np.isfinite(wn).all() or (wn < 0).any():
        raise FloatingPointError("edge weights contain negative or non-finite values")
    n_zero = int((wn <= W_FLOOR).sum())                    # directed count; zero-length edges are floored, not dropped
    wn = np.maximum(wn, W_FLOOR)
    Wd = sp.csr_matrix((wn, indices, indptr), shape=(N, N))
    asym = float(abs(Wd - Wd.T).max())
    Ws = (0.5 * (Wd + Wd.T)).tocsr(); Ws.sort_indices()
    if not np.array_equal(Ws.indptr, indptr):
        raise RuntimeError("symmetrised graph pattern changed; the union kNN graph must be symmetric")
    und = sp.triu(Ws, k=1).data
    q = np.quantile(und, [0, .01, .25, .5, .75, .9, .99, 1.0])
    info.update({"edge_weight_quantiles_0_1_25_50_75_90_99_100": [float(x) for x in q],
                 "undirected_edges": int(und.size), "zero_weight_directed_edges_floored": n_zero,
                 "nonfinite_edges": 0, "directed_asymmetry_max_abs": asym, "weight_floor": W_FLOOR})
    return Ws, info


# =============================================================================================
# geodesics
# =============================================================================================
@torch.no_grad()
def geodesic_gpu(Ws, dev, src_block=64, edge_chunk=1_000_000, max_sweeps=100000):
    """All-pairs shortest paths by in-place min-plus edge relaxation for blocks of sources (Bellman-Ford on GPU)."""
    N = Ws.shape[0]
    src_e = torch.from_numpy(np.repeat(np.arange(N), np.diff(Ws.indptr)).astype(np.int64)).to(dev)
    dst_e = torch.from_numpy(Ws.indices.astype(np.int64)).to(dev)
    w_e = torch.from_numpy(Ws.data.astype(np.float32)).to(dev)
    E = len(w_e)
    D = torch.empty((N, N), dtype=torch.float32, device=dev)
    max_sw = 0
    t0 = time.time()
    for s0 in range(0, N, src_block):
        s1 = min(s0 + src_block, N); b = s1 - s0
        Db = torch.full((b, N), float("inf"), device=dev)
        Db[torch.arange(b, device=dev), torch.arange(s0, s1, device=dev)] = 0
        for sweep in range(max_sweeps):
            before = Db.clone()
            for c0 in range(0, E, edge_chunk):
                c1 = min(c0 + edge_chunk, E)
                cand = Db[:, src_e[c0:c1]] + w_e[c0:c1]
                Db.scatter_reduce_(1, dst_e[c0:c1].view(1, -1).expand(b, -1).contiguous(), cand,
                                   reduce="amin", include_self=True)
            if not (Db < before).any():
                break
        else:
            raise RuntimeError("geodesic relaxation did not converge")
        max_sw = max(max_sw, sweep + 1)
        D[s0:s1] = Db
        if (s0 // src_block) % 20 == 0:
            log(f"  geodesics: sources {s1}/{N} ({time.time() - t0:.0f}s, sweeps {sweep + 1})")
    return D, max_sw


def geodesic_scipy(Ws, dev, chunk=256):
    N = Ws.shape[0]
    D = torch.empty((N, N), dtype=torch.float32, device=dev)
    for s0 in range(0, N, chunk):
        s1 = min(s0 + chunk, N)
        D[s0:s1] = torch.from_numpy(csgraph.dijkstra(Ws, directed=True, indices=np.arange(s0, s1)).astype(np.float32)).to(dev)
        log(f"  dijkstra: sources {s1}/{N}")
    return D


# =============================================================================================
# affinity, spectral clustering, k-means
# =============================================================================================
def affinity(D, q):
    sig = torch.topk(D, q + 1, dim=1, largest=False).values[:, -1]      # distance to the q-th nearest OTHER node
    if not torch.isfinite(sig).all():
        raise ValueError("a node has fewer than q reachable nodes; the graph is disconnected")
    sig = sig.clamp_min(1e-12)
    Wm = torch.exp(-(D * D) / (sig[:, None] * sig[None, :]))
    Wm.fill_diagonal_(0)
    return Wm, sig


def kmeans(Y, K, n_init, seed, max_iter=300, tol=1e-10):
    Yc = Y.double().cpu()
    N = Yc.shape[0]
    g = torch.Generator().manual_seed(seed)
    best = (float("inf"), None)
    for r in range(n_init):
        c = [Yc[torch.randint(N, (1,), generator=g)].squeeze(0)]
        d2 = ((Yc - c[0]) ** 2).sum(1)
        for _ in range(1, K):
            idx = torch.multinomial(d2 / d2.sum().clamp_min(1e-300), 1, generator=g)
            c.append(Yc[idx].squeeze(0)); d2 = torch.minimum(d2, ((Yc - c[-1]) ** 2).sum(1))
        C = torch.stack(c)
        for it in range(max_iter):
            dist = torch.cdist(Yc, C) ** 2
            lab = dist.argmin(1)
            Cn = C.clone()
            for k in range(K):
                m = lab == k
                Cn[k] = Yc[m].mean(0) if m.any() else Yc[dist.min(1).values.argmax()]
            shift = ((Cn - C) ** 2).sum().item(); C = Cn
            if shift < tol:
                break
        dist = torch.cdist(Yc, C) ** 2
        lab = dist.argmin(1); inertia = dist.min(1).values.sum().item()
        if inertia < best[0]:
            best = (inertia, lab.clone())
    return best[1].numpy(), best[0]


def spectral(D, q, K, n_init, seed, dev):
    Wm, sig = affinity(D, q)
    deg = Wm.sum(1).double()
    if (deg <= 0).any():
        raise ValueError("zero-degree node in the affinity matrix")
    dinv = deg.rsqrt()
    M = Wm.double() * dinv[:, None] * dinv[None, :]
    del Wm
    M = 0.5 * (M + M.T)
    ev, V = torch.linalg.eigh(M)                                        # ascending; Lsym = I - M
    top = torch.flip(ev[-(K + 4):], dims=[0])                           # largest M <-> smallest Lsym
    lsym = (1.0 - top).cpu().numpy()
    Y = V[:, -K:]
    Y = Y / Y.norm(dim=1, keepdim=True).clamp_min(1e-12)
    del M, V
    labels, inertia = kmeans(Y, K, n_init, seed)
    return labels, {"q": q, "lsym_eigenvalues_smallest": [float(x) for x in lsym], "kmeans_inertia": inertia,
                    "sigma_min_median_max": [float(sig.min()), float(sig.median()), float(sig.max())],
                    "cluster_sizes": np.bincount(labels, minlength=K).tolist()}


def ari(a, b):
    a = np.unique(a, return_inverse=True)[1]; b = np.unique(b, return_inverse=True)[1]
    ct = np.bincount(a * (b.max() + 1) + b, minlength=(a.max() + 1) * (b.max() + 1)).reshape(a.max() + 1, -1).astype(np.float64)
    c2 = lambda x: x * (x - 1) / 2
    s_ij, s_a, s_b = c2(ct).sum(), c2(ct.sum(1)).sum(), c2(ct.sum(0)).sum()
    exp = s_a * s_b / c2(float(len(a)))
    den = 0.5 * (s_a + s_b) - exp
    return float((s_ij - exp) / den) if den != 0 else 1.0


# =============================================================================================
# experts: one streaming pass over the Jbar files
# =============================================================================================
@torch.no_grad()
def accumulate_experts(args, nodes, labels, n_clusters, dev, chunk_tokens=8):
    N = len(nodes)
    d = args.d_model
    sums = torch.zeros((n_clusters, d, d), dtype=torch.float64, device=dev)
    node_sq = np.zeros(N)
    tasks = []
    for p in np.unique(nodes[:, 0]):
        rows = np.nonzero(nodes[:, 0] == p)[0]
        for r0 in range(0, len(rows), chunk_tokens):
            rr = rows[r0:r0 + chunk_tokens]
            tasks.append((int(p), rr))

    def read(task):
        p, rr = task
        Jm = np.load(s1_file(args, p, "Jbar_by_source.npy"), mmap_mode="r")
        ts = nodes[rr, 1]
        assert (np.diff(ts) == 1).all()
        return np.array(Jm[ts[0]:ts[-1] + 1])

    lab_t = torch.from_numpy(labels.astype(np.int64)).to(dev)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(read, t) for t in tasks[:3]]
        for i, task in enumerate(tasks):
            arr = futs[i].result()
            if i + 3 < len(tasks):
                futs.append(ex.submit(read, tasks[i + 3]))
            futs[i] = None
            rr = task[1]
            x = torch.from_numpy(arr).to(dev).double()
            if not torch.isfinite(x).all():
                raise FloatingPointError(f"non-finite Jbar in prompt {task[0]}")
            sums.index_add_(0, lab_t[rr], x)
            node_sq[rr] = (x * x).sum((1, 2)).cpu().numpy()
            del x, arr
            if i % 50 == 0:
                log(f"  experts: block {i}/{len(tasks)} ({time.time() - t0:.0f}s)")
    cnt = np.bincount(labels, minlength=n_clusters)
    ssq = np.array([node_sq[labels == c].sum() for c in range(n_clusters)])
    sum_norm2 = (sums * sums).sum((1, 2)).cpu().numpy()
    within = ssq - np.where(cnt > 0, sum_norm2 / np.maximum(cnt, 1), 0.0)
    experts = (sums / torch.from_numpy(np.maximum(cnt, 1)).to(dev).double()[:, None, None]).float().cpu().numpy()
    stats = {"cluster_counts": cnt.tolist(), "sum_of_squares_per_cluster": ssq.tolist(),
             "within_sum_of_squares_per_cluster": within.tolist(),
             "expert_frobenius_norm": [float(np.linalg.norm(experts[c])) for c in range(n_clusters)]}
    return experts, node_sq, stats


# =============================================================================================
# run (one metric per rank)
# =============================================================================================
def run(args):
    dev = get_dev()
    metric = args.metric or METRICS[args.rank]
    out = Path(args.out_dir) / metric; out.mkdir(parents=True, exist_ok=True)
    log(f"[RUN] rank {args.rank} metric={metric} host={os.uname().nodename} device={dev}")
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    C, _ = load_common(args, dev, need_geometry=metric in ("euclid", "fisher"))
    nodes = C["nodes"]; N = len(nodes)
    cfg = C["cfg"]; args.d_model = cfg["d"]
    report = {"metric": metric, "N": N, "args": {k: v for k, v in vars(args).items() if not k.startswith("_")}}
    K = args.n_clusters
    t_all = time.time()

    if metric == "baseline":
        labels = np.zeros(N, dtype=np.int64); n_clusters = 1
    else:
        t0 = time.time()
        Ws, winfo = build_weights(args, metric, C, dev)
        report["edges"] = winfo; report["time_edges_s"] = time.time() - t0
        log(f"[EDGES] {winfo['undirected_edges']} edges, quantiles {np.round(winfo['edge_weight_quantiles_0_1_25_50_75_90_99_100'], 4).tolist()}")
        ncomp, comp = csgraph.connected_components(Ws, directed=False)
        csz = sorted(np.bincount(comp).tolist(), reverse=True)
        report["components"] = {"count": int(ncomp), "sizes_top": csz[:10]}
        log(f"[GRAPH] connected components: {ncomp} sizes {csz[:5]}")
        if ncomp > 1 and not args.allow_disconnected:
            (out / "report.json").write_text(json.dumps(report, indent=1))
            raise RuntimeError(f"graph has {ncomp} connected components; revisit k / symmetrisation (see the tex, Step 3)")
        gpath = out / "geodesic_fp32.npy"
        t0 = time.time()
        if args.reuse_geodesic and gpath.exists():
            D = torch.from_numpy(np.load(gpath)).to(dev); report["geodesic_backend"] = "reused file"
        elif args.geodesic_backend == "gpu":
            D, sweeps = geodesic_gpu(Ws, dev, args.geo_src_block, args.geo_edge_chunk)
            report["geodesic_backend"] = f"gpu min-plus relaxation (max sweeps {sweeps})"
        else:
            D = geodesic_scipy(Ws, dev); report["geodesic_backend"] = "scipy dijkstra"
        report["time_geodesic_s"] = time.time() - t0
        # sanity: symmetric, zero diagonal, finite (unless disconnected), plus an independent Dijkstra check
        D = 0.5 * (D + D.T)
        sym_err = float((D - D.T).abs().max())
        rng = np.random.default_rng(0)
        chk = rng.choice(N, size=min(args.verify_dijkstra, N), replace=False)
        ref = csgraph.dijkstra(Ws, directed=True, indices=chk)
        mine = D[torch.from_numpy(chk).to(dev)].double().cpu().numpy()
        fin = np.isfinite(ref)
        rel = float(np.max(np.abs(mine[fin] - ref[fin]) / (np.abs(ref[fin]) + 1e-9)))
        report["geodesic_checks"] = {"max_asymmetry": sym_err, "max_diag": float(torch.diagonal(D).abs().max()),
                                     "n_nonfinite": int((~torch.isfinite(D)).sum()),
                                     "dijkstra_reference_sources": int(len(chk)), "dijkstra_max_rel_err": rel,
                                     "min_offdiag_zero_pairs": int(((D == 0).sum() - N).item())}
        log(f"[GEODESIC] checks {report['geodesic_checks']}")
        if rel > 1e-3:
            raise RuntimeError(f"GPU geodesics disagree with scipy Dijkstra (rel {rel:.3g})")
        if args.save_geodesic and not (args.reuse_geodesic and gpath.exists()):
            np.save(gpath, D.cpu().numpy())
        qs = [int(x) for x in args.q.split(",")]
        runs = {}
        for q in qs:
            t0 = time.time()
            lab_q, info = spectral(D, q, K, args.kmeans_inits, args.seed, dev)
            info["time_s"] = time.time() - t0; runs[q] = (lab_q, info)
            np.save(out / f"labels_q{q}.npy", lab_q)
            log(f"[CLUSTER q={q}] sizes {info['cluster_sizes']} eig {np.round(info['lsym_eigenvalues_smallest'][:K + 2], 5).tolist()}")
        labels, main_info = runs[qs[0]]
        n_clusters = K
        report["spectral"] = main_info
        report["q_sweep"] = {str(q): {"cluster_sizes": runs[q][1]["cluster_sizes"], "ari_vs_main": ari(runs[q][0], labels)}
                             for q in qs}
        small = [i for i, s in enumerate(main_info["cluster_sizes"]) if s < 0.005 * N]
        report["empty_or_tiny_clusters"] = small
        del D, Ws
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    np.save(out / "labels.npy", labels)
    assert labels.shape == (N,) and labels.min() >= 0 and labels.max() < n_clusters

    t0 = time.time()
    experts, node_sq, stats = accumulate_experts(args, nodes, labels, n_clusters, dev)
    report["time_experts_s"] = time.time() - t0
    report["experts"] = stats
    np.save(out / "expert_jacobians_fp32.npy", experts)
    np.save(out / "node_jbar_sqnorm.npy", node_sq)
    assert experts.shape == (n_clusters, cfg["d"], cfg["d"])
    report["time_total_s"] = time.time() - t_all
    (out / "report.json").write_text(json.dumps(report, indent=1))
    (Path(args.out_dir) / f"done_{metric}").write_text(time.strftime("%F %T"))
    log(f"[DONE] {metric} in {report['time_total_s']:.0f}s; experts {experts.shape}")


# =============================================================================================
# report
# =============================================================================================
def make_report(args):
    root = Path(args.out_dir)
    R = {m: json.loads((root / m / "report.json").read_text()) for m in METRICS}
    lab = {m: np.load(root / m / "labels.npy") for m in METRICS if m != "baseline"}
    N = R["baseline"]["N"]
    ss_total = R["baseline"]["experts"]["within_sum_of_squares_per_cluster"][0]
    out = {"N": N, "SS_total_about_global_mean": ss_total, "metrics": {}}
    gm = np.load(root / "baseline" / "expert_jacobians_fp32.npy", mmap_mode="r")[0]
    for m in lab:
        e = R[m]["experts"]
        within = float(np.sum(e["within_sum_of_squares_per_cluster"]))
        ex = np.load(root / m / "expert_jacobians_fp32.npy", mmap_mode="r")
        cnt = np.array(e["cluster_counts"], dtype=np.float64)
        recon = sum(cnt[c] * np.asarray(ex[c], dtype=np.float64) for c in range(len(cnt))) / N
        out["metrics"][m] = {
            "cluster_sizes": e["cluster_counts"], "R2_variance_explained": 1 - within / ss_total,
            "components": R[m]["components"], "lsym_eigenvalues": R[m]["spectral"]["lsym_eigenvalues_smallest"],
            "kmeans_inertia": R[m]["spectral"]["kmeans_inertia"], "tiny_clusters": R[m]["empty_or_tiny_clusters"],
            "q_sweep_ari_vs_main": {q: v["ari_vs_main"] for q, v in R[m]["q_sweep"].items()},
            "weighted_expert_mean_vs_baseline_rel_err": float(np.linalg.norm(recon - np.asarray(gm, dtype=np.float64)) /
                                                             (np.linalg.norm(np.asarray(gm, dtype=np.float64)) + 1e-30)),
            "geodesic_checks": R[m]["geodesic_checks"], "edges": R[m]["edges"]}
    ms = list(lab)
    out["partition_ARI"] = {f"{a}~{b}": ari(lab[a], lab[b]) for i, a in enumerate(ms) for b in ms[i + 1:]}
    (root / "stage2_summary.json").write_text(json.dumps(out, indent=1))
    log(json.dumps({k: v for k, v in out.items() if k != "metrics"}, indent=1))
    for m, v in out["metrics"].items():
        log(f"{m:14s} sizes={v['cluster_sizes']} R2={v['R2_variance_explained']:.4f} "
            f"cross-check err={v['weighted_expert_mean_vs_baseline_rel_err']:.2e}")


# =============================================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "run", "report"])
    ap.add_argument("--stage1-dir", required=True)
    ap.add_argument("--stage1-world", type=int, default=4, help="number of Stage-1 shards (prompt p is in node_{p % world})")
    ap.add_argument("--geometry-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-prompts", type=int, default=100)
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--skip-first", type=int, default=1)
    ap.add_argument("--k", type=int, default=200)
    ap.add_argument("--knn-metric", choices=["l2", "cosine"], default="l2")
    ap.add_argument("--exclude-same-prompt", action="store_true")
    ap.add_argument("--metric", choices=METRICS, default=None, help="default: by SLURM_PROCID")
    ap.add_argument("--n-clusters", type=int, default=8)
    ap.add_argument("--q", default="50", help="local-scale rank(s); first one drives the experts, others are a sensitivity sweep, e.g. 50,20,100")
    ap.add_argument("--kmeans-inits", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bc-min", type=float, default=1e-12, help="clamp for the Bhattacharyya coefficient before the log")
    ap.add_argument("--bhatt-block", type=int, default=512)
    ap.add_argument("--fisher-reg", type=float, default=0.0, help="G <- G + reg * tr(G)/m * I")
    ap.add_argument("--geodesic-backend", choices=["gpu", "scipy"], default="gpu")
    ap.add_argument("--geo-src-block", type=int, default=64)
    ap.add_argument("--geo-edge-chunk", type=int, default=1_000_000)
    ap.add_argument("--verify-dijkstra", type=int, default=8, help="sources re-checked with scipy Dijkstra")
    ap.add_argument("--allow-disconnected", action="store_true")
    ap.add_argument("--save-geodesic", action="store_true")
    ap.add_argument("--reuse-geodesic", action="store_true")
    ap.add_argument("--rank", type=int, default=int(os.environ.get("SLURM_PROCID", "0")))
    args = ap.parse_args()
    {"prep": prep, "run": run, "report": make_report}[args.cmd](args)


if __name__ == "__main__":
    main()
