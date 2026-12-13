#!/usr/bin/env python
"""
Activation geometry on a 4-node Slurm allocation (1 x A100-40GB per node).

Modes (run in this order):
  prep       build reference.json / query.json (token ids) from WikiText      [single process]
  extract    hidden states of one layer, one shard per rank                  [srun, 4 tasks]
  merge      merge shards, centre, write final fp16 memmaps                  [single process]
  twonn      TwoNN ratios on a random sample of reference tokens             [srun, 4 tasks]
  twonn-agg  combine ranks -> d_mle with a prompt-level bootstrap CI         [single process]
  tangent    kernel-weighted local PCA at every query token                  [srun, 4 tasks]

Changes versus the original slurm_worker.py (details in the chat reply):
  * exact GPU brute-force kNN (torch matmul + topk) instead of FAISS IVF-Flat
  * neighbours from the SAME prompt are excluded for TwoNN, and the attention-sink token is dropped
  * local PCA supports query-point centering (selected in the notebook), distances are recomputed exactly
  * bf16 forward pass (fp16 can overflow on massive activations), rank taken from SLURM_PROCID
"""
import os, gc, json, time, argparse, warnings, sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm


# ----------------------------------------------------------------------------
# small utilities
# ----------------------------------------------------------------------------
def env_int(*names, default):
    for n in names:
        v = os.environ.get(n)
        if v not in (None, ""):
            return int(v)
    return default


def get_device():
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def act_dir(args):
    d = Path(args.output_dir) / "activations"
    d.mkdir(parents=True, exist_ok=True)
    return d


def mark_done(args, name):
    d = Path(args.output_dir) / "done"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}_rank{args.rank}").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))


def get_hidden_size(cfg):
    if getattr(cfg, "hidden_size", None) is not None:
        return int(cfg.hidden_size)
    tc = getattr(cfg, "text_config", None)
    if getattr(tc, "hidden_size", None) is not None:
        return int(tc.hidden_size)
    raise ValueError("Cannot determine hidden_size from model config.")


def resolve_layer(model, layer_idx, module_path=None):
    modules = dict(model.named_modules())
    if module_path:
        if module_path not in modules:
            raise KeyError(f"Configured module path not found: {module_path}")
        return modules[module_path], module_path
    for path in ["model.layers", "model.language_model.layers", "language_model.layers",
                 "transformer.h", "gpt_neox.layers"]:
        if path in modules and len(modules[path]) > layer_idx:
            return modules[path][layer_idx], f"{path}.{layer_idx}"
    likely = [n for n, _ in model.named_modules() if n.endswith(".layers") or n.endswith(".h")]
    raise RuntimeError(f"Cannot auto-detect transformer layers. Candidates: {likely[:30]}")


def load_model(args):
    from transformers import AutoModelForCausalLM
    kw = dict(device_map={"": 0}, low_cpu_mem_usage=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=torch.bfloat16, **kw)
    except TypeError:  # older transformers
        model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.bfloat16, **kw)
    model.eval()
    model.config.use_cache = False
    return model


# ----------------------------------------------------------------------------
# prep: token-id files
# ----------------------------------------------------------------------------
def prep(args):
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model_id)
    ds = load_dataset("Salesforce/wikitext", args.wikitext_config, split="train")
    texts = []
    for t in tqdm(ds["text"], desc="Preparing WikiText prompts", unit="paragraph", disable=False, mininterval=5, dynamic_ncols=False, ascii=True):
        t = t.strip()
        if len(t) > 400 and not t.startswith("="):
            texts.append(t.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", "."))
    rng = np.random.default_rng(args.seed)
    rng.shuffle(texts)
    need = args.n_reference + args.n_query
    recs = []
    for t in texts:
        ids = tok(t, add_special_tokens=False)["input_ids"]
        if len(ids) >= args.tokens:
            recs.append({"input_ids": [int(i) for i in ids[:args.tokens]]})
        if len(recs) == need:
            break
    if len(recs) < need:
        raise RuntimeError(f"Only {len(recs)} usable paragraphs, need {need}. "
                           f"Try --wikitext-config wikitext-103-raw-v1")
    d = Path(args.data_dir)
    d.mkdir(parents=True, exist_ok=True)
    (d / "reference.json").write_text(json.dumps(recs[:args.n_reference]))
    (d / "query.json").write_text(json.dumps(recs[args.n_reference:]))
    print(f"wrote {args.n_reference} reference and {args.n_query} query prompts "
          f"of {args.tokens} tokens to {d}")


def load_ids(args, split):
    """Load a split from either a legacy list or a metadata-wrapped prompt file.

    Accepted formats:
      [ {"input_ids": [...]}, ... ]
      {"role": "reference|query", "prompts": [{"id": ..., "text": ..., "input_ids": [...]}, ...]}

    Prefer the canonical <split>.json when present; otherwise use the matching
    <split>_*.json file. Validate role, count, and every token sequence before
    returning so a wrong/stale file cannot silently enter the pipeline.
    """
    d = Path(args.data_dir)
    canonical = d / f"{split}.json"
    if canonical.exists():
        candidates = [canonical]
    else:
        candidates = sorted(d.glob(f"{split}_*.json"))
    if not candidates:
        raise FileNotFoundError(f"No {split}.json or {split}_*.json in {d}")

    # A canonical file is authoritative if present. Otherwise require exactly
    # one suffixed candidate; don't silently pick an arbitrary stale split.
    if len(candidates) > 1:
        raise RuntimeError(
            f"Multiple candidate files for {split}: {[p.name for p in candidates]}. "
            "Keep only the intended split file, or rename the intended one to "
            f"{split}.json."
        )
    p = candidates[0]
    payload = json.loads(p.read_text())

    if isinstance(payload, dict) and "prompts" in payload:
        role = payload.get("role")
        if role is not None and role != split:
            raise ValueError(f"{p}: metadata role is {role!r}, expected {split!r}")
        declared_tokens = payload.get("sequence_length")
        if declared_tokens is not None and int(declared_tokens) != args.tokens:
            raise ValueError(
                f"{p}: metadata sequence_length={declared_tokens}, expected {args.tokens}"
            )
        recs = payload["prompts"]
    else:
        recs = payload

    if not isinstance(recs, list):
        raise TypeError(f"{p}: expected a prompt list or a dict containing 'prompts'")

    expected_count = args.n_reference if split == "reference" else args.n_query
    if len(recs) != expected_count:
        raise ValueError(f"{p}: contains {len(recs)} prompts, expected {expected_count}")

    ids = []
    for i, rec in enumerate(recs):
        if isinstance(rec, dict):
            if "input_ids" not in rec:
                raise KeyError(f"{p}: prompt {i} has no 'input_ids' field")
            token_ids = rec["input_ids"]
        else:
            token_ids = rec
        if not isinstance(token_ids, list) or len(token_ids) != args.tokens:
            got = len(token_ids) if hasattr(token_ids, "__len__") else type(token_ids).__name__
            raise ValueError(f"{p}: prompt {i} has {got} ids, expected {args.tokens}")
        ids.append(token_ids)

    arr = np.asarray(ids, dtype=np.int64)
    if arr.shape != (expected_count, args.tokens):
        raise ValueError(f"{p}: unexpected token array shape {arr.shape}")
    print(f"[rank {args.rank}] loaded {split}: {p.name}, shape={arr.shape}", flush=True)
    return arr


# ----------------------------------------------------------------------------
# extract
# ----------------------------------------------------------------------------
def extract(args):
    splits = ["reference", "query"] if args.split == "both" else [args.split]
    data = {s: load_ids(args, s) for s in splits}
    model = load_model(args)
    D = get_hidden_size(model.config)
    layer, resolved = resolve_layer(model, args.layer, args.layer_module_path)
    print(f"[rank {args.rank}] layer={resolved} D={D}", flush=True)

    captured = {}

    def hook(module, inputs, output):
        out = output[0] if isinstance(output, (tuple, list)) else output
        if not torch.is_tensor(out) or out.ndim != 3:
            raise RuntimeError(f"Unexpected hooked output: {type(out)}")
        captured["x"] = out.detach()

    handle = layer.register_forward_hook(hook)
    T = args.tokens
    out_dir = act_dir(args)
    for split in splits:
        ids_all = data[split]
        mine = np.arange(args.rank, len(ids_all), args.world_size, dtype=np.int64)
        shard = np.lib.format.open_memmap(out_dir / f"{split}_rank{args.rank}.npy", mode="w+",
                                          dtype=np.float16, shape=(len(mine) * T, D))
        max_abs, n_clip, t0 = 0.0, 0, time.time()
        batch_starts = range(0, len(mine), args.batch_size)
        for s in tqdm(batch_starts, desc=f"rank{args.rank} extract {split}", unit="batch", disable=False, mininterval=5, dynamic_ncols=False, ascii=True):
            sel = mine[s:s + args.batch_size]
            x = torch.from_numpy(ids_all[sel]).to("cuda:0")
            captured.clear()
            with torch.inference_mode():
                model(input_ids=x, use_cache=False)
            a = captured["x"].float()
            if not torch.isfinite(a).all():
                raise RuntimeError("non-finite activations")
            # position 0 (attention sink) can be huge; fp16 max is 65504
            max_abs = max(max_abs, a[:, args.skip_tokens:].abs().max().item())
            n_clip += int((a.abs() > 60000).sum().item())
            a = a.clamp(-60000, 60000).half().cpu().numpy().reshape(-1, D)
            shard[s * T:(s + len(sel)) * T] = a
        shard.flush()
        np.save(out_dir / f"{split}_rank{args.rank}_prompt_ids.npy", mine.astype(np.int32))
        print(f"[rank {args.rank}] {split}: {len(mine)} prompts, max|act| (non-sink)={max_abs:.1f}, "
              f"clipped values={n_clip}", flush=True)
    handle.remove()
    del model
    gc.collect()
    torch.cuda.empty_cache()
    mark_done(args, "extract")


# ----------------------------------------------------------------------------
# merge: shards -> centred fp16 memmaps (single process)
# ----------------------------------------------------------------------------
def merge(args):
    d, T, L = act_dir(args), args.tokens, args.layer

    def shards(split):
        out = []
        for r in range(args.world_size):
            a = np.load(d / f"{split}_rank{r}.npy", mmap_mode="r")
            ids = np.load(d / f"{split}_rank{r}_prompt_ids.npy")
            if a.shape[0] != len(ids) * T:
                raise ValueError(f"{split} rank {r}: shape {a.shape} vs {len(ids)} prompts")
            out.append((a, ids))
        return out

    sh = {s: shards(s) for s in ("reference", "query")}
    D = sh["reference"][0][0].shape[1]

    # mean of reference tokens, excluding the first `skip_tokens` positions of each prompt
    s64, cnt = np.zeros(D, np.float64), 0
    for a, ids in sh["reference"]:
        v = a.reshape(len(ids), T, D)
        for p0 in tqdm(range(0, len(ids), 64), desc="merge reference mean", unit="chunk", disable=False, mininterval=5, dynamic_ncols=False, ascii=True):
            blk = v[p0:p0 + 64, args.skip_tokens:, :]
            s64 += blk.sum(axis=(0, 1), dtype=np.float64)
            cnt += blk.shape[0] * blk.shape[1]
    mean = (s64 / cnt).astype(np.float32)
    np.save(d / f"mean_layer{L}.npy", mean)

    meta = {"tokens_per_prompt": T, "layer_idx": L, "skip_tokens": args.skip_tokens,
            "dtype": "float16", "centered_with": f"mean_layer{L}.npy"}
    for split in ("reference", "query"):
        n = sum(len(ids) for _, ids in sh[split])
        out = np.memmap(d / f"{split}_layer{L}.f16.mmap", mode="w+", dtype=np.float16, shape=(n * T, D))
        for a, ids in sh[split]:
            for li, pid in enumerate(tqdm(ids, desc=f"merge {split} prompts", unit="prompt", disable=False, mininterval=5, dynamic_ncols=False, ascii=True)):
                blk = a[li * T:(li + 1) * T].astype(np.float32) - mean
                out[int(pid) * T:(int(pid) + 1) * T] = blk.astype(np.float16)
        out.flush()
        del out
        meta[f"{split}_shape"] = [n * T, D]
        print(f"merged {split}: {n} prompts -> {(n * T, D)}")
    (d / "activation_meta.json").write_text(json.dumps(meta, indent=2))


# ----------------------------------------------------------------------------
# exact kNN on the GPU
# ----------------------------------------------------------------------------
@torch.no_grad()
def knn_exact(Q, X, xn, k, q_group=None, x_group=None, chunk=512):
    """Exact k nearest neighbours by squared L2 (fp32 matmul, no TF32).

    Q [B,D], X [N,D], xn = (X*X).sum(1). If q_group / x_group are given, columns whose group id
    equals the query's group id are excluded (same prompt, or the point itself).
    Returns (idx [B,k], approx_d2 [B,k]) sorted ascending. Callers recompute exact d2 from the rows.
    """
    outI, outD = [], []
    for s in range(0, Q.shape[0], chunk):
        q = Q[s:s + chunk]
        d2 = q @ X.T
        d2.mul_(-2).add_(xn[None, :]).add_((q * q).sum(1, keepdim=True)).clamp_(min=0)
        if q_group is not None:
            d2.masked_fill_(q_group[s:s + chunk, None] == x_group[None, :], float("inf"))
        dv, iv = torch.topk(d2, k, dim=1, largest=False)
        outD.append(dv)
        outI.append(iv)
        del d2
    return torch.cat(outI), torch.cat(outD)


def load_reference(args, device):
    """Reference tokens (minus skipped positions) as one fp32 tensor on the GPU."""
    d = act_dir(args)
    meta = json.loads((d / "activation_meta.json").read_text())
    N, D = meta["reference_shape"]
    T, skip, L = meta["tokens_per_prompt"], meta["skip_tokens"], meta["layer_idx"]
    X = np.memmap(d / f"reference_layer{L}.f16.mmap", mode="r", dtype=np.float16, shape=(N, D))
    P = N // T
    keep = T - skip
    Xg = torch.empty((P * keep, D), dtype=torch.float32, device=device)
    v = X.reshape(P, T, D)
    for p0 in tqdm(range(0, P, 64), desc="Loading reference vectors to GPU", unit="chunk", disable=False, mininterval=5, dynamic_ncols=False, ascii=True):
        blk = np.asarray(v[p0:p0 + 64, skip:, :], dtype=np.float32).reshape(-1, D)
        Xg[p0 * keep:p0 * keep + blk.shape[0]] = torch.from_numpy(blk).to(device)
    xn = (Xg * Xg).sum(1)
    prompt = torch.from_numpy(np.repeat(np.arange(P), keep)).to(device)
    return Xg, xn, prompt, meta


# ----------------------------------------------------------------------------
# TwoNN
# ----------------------------------------------------------------------------
@torch.no_grad()
def twonn_ratios(Xg, xn, prompt, ids, k_cand=16, exclude_same_prompt=True, dup_tol=1e-10, batch=512):
    """mu = r2/r1 for the reference points `ids` (indices into Xg). Exact distances on k_cand candidates."""
    dev = Xg.device
    own = torch.arange(Xg.shape[0], device=dev)
    xg = prompt if exclude_same_prompt else own
    mu, r1s, r2s, pid, n_dup = [], [], [], [], 0
    for s in tqdm(range(0, len(ids), batch), desc="TwoNN exact search", unit="batch", disable=False, mininterval=5, dynamic_ncols=False, ascii=True):
        i = ids[s:s + batch]
        Q = Xg[i]
        qg = xg[i]
        I, _ = knn_exact(Q, Xg, xn, k_cand, qg, xg, chunk=batch)
        d2 = ((Xg[I] - Q[:, None, :]) ** 2).sum(-1)               # exact fp32 distances
        qn = (Q * Q).sum(1, keepdim=True)
        dup = d2 <= dup_tol * qn                                    # identical vectors
        n_dup += int(dup.sum())
        d2 = torch.where(dup | ~torch.isfinite(d2), torch.full_like(d2, float("inf")), d2)
        d2, _ = torch.sort(d2, dim=1)
        ok = torch.isfinite(d2[:, 1])
        r1, r2 = d2[ok, 0].sqrt(), d2[ok, 1].sqrt()
        pid.append(prompt[i][ok].cpu())
        mu.append((r2 / r1).cpu())
        r1s.append(r1.cpu())
        r2s.append(r2.cpu())
    return (torch.cat(mu).numpy().astype(np.float64), torch.cat(r1s).numpy(), torch.cat(r2s).numpy(),
            torch.cat(pid).numpy(), n_dup)


def twonn(args):
    dev = get_device()
    Xg, xn, prompt, meta = load_reference(args, dev)
    rng = np.random.default_rng(args.seed)
    sample = rng.choice(Xg.shape[0], size=min(args.twonn_sample_size, Xg.shape[0]), replace=False)
    mine = torch.from_numpy(sample[args.rank::args.world_size]).to(dev)
    t0 = time.time()
    mu, r1, r2, pid, n_dup = twonn_ratios(Xg, xn, prompt, mine, args.twonn_k, args.exclude_same_prompt,
                                          batch=args.search_batch)
    out = Path(args.output_dir) / "twonn"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"twonn_rank{args.rank}.npz", mu=mu, r1=r1, r2=r2, prompt=pid)
    print(f"[rank {args.rank}] {len(mu)} ratios ({n_dup} duplicate hits dropped) in {time.time() - t0:.0f}s",
          flush=True)
    mark_done(args, "twonn")


def twonn_agg(args):
    out = Path(args.output_dir) / "twonn"
    mu, pr = [], []
    for r in range(args.world_size):
        with np.load(out / f"twonn_rank{r}.npz") as z:
            mu.append(z["mu"])
            pr.append(z["prompt"])
    mu, pr = np.concatenate(mu), np.concatenate(pr)
    good = np.isfinite(mu) & (mu > 1.0)
    mu, pr = mu[good], pr[good]
    logmu = np.log(mu)
    d_mle = float(1.0 / logmu.mean())
    # cluster bootstrap over prompts (tokens of one prompt are not independent)
    up, inv = np.unique(pr, return_inverse=True)
    s_log = np.bincount(inv, weights=logmu)
    s_n = np.bincount(inv).astype(np.float64)
    rng = np.random.default_rng(args.seed)
    boots = []
    for _ in tqdm(range(1000), desc="TwoNN bootstrap CI", unit="replicate", disable=False, mininterval=5, dynamic_ncols=False, ascii=True):
        pick = rng.integers(0, len(up), len(up))
        boots.append(s_n[pick].sum() / s_log[pick].sum())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    summary = {"d_mle": d_mle, "ci95": [float(lo), float(hi)], "n_valid": int(len(mu)),
               "n_prompts_in_sample": int(len(up))}
    (out / "twonn_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


# ----------------------------------------------------------------------------
# kernel-weighted local PCA
# ----------------------------------------------------------------------------
@torch.no_grad()
def kernel_local_pca(P, Nbr, m, bw_mult=1.0, center="mean"):
    """Gaussian-kernel-weighted local PCA.

    P [T,D] query points, Nbr [T,k,D] their neighbours. Weights w_i = exp(-r_i^2 / (2 h^2)),
    h = bw_mult * median_i r_i with r_i the EXACT distance ||n_i - p||.
    Weighted covariance C = sum_i w_i (n_i - c)(n_i - c)^T / sum_i w_i, centre c = weighted mean
    ("mean", the usual tangent estimator) or the query point itself ("point").
    The top-m eigenvectors are obtained from the k x k dual Gram matrix (fp64 eigh).
    Returns basis [T,D,m] (columns orthonormal, descending variance), variances [T,m], info dict.
    """
    T, k, D = Nbr.shape
    delta = Nbr - P[:, None, :]
    r = (delta * delta).sum(-1).sqrt()
    h = (torch.median(r, dim=1).values * bw_mult).clamp_min(1e-12)
    w = torch.exp(-0.5 * (r / h[:, None]) ** 2)                      # [T,k]
    ws = w.sum(1)
    if center == "mean":
        c = (w[:, :, None] * delta).sum(1) / ws[:, None]             # [T,D]
        delta = delta - c[:, None, :]
    B = delta * w.sqrt()[:, :, None]                                  # [T,k,D]
    gram = torch.bmm(B, B.transpose(1, 2)).double()
    gram = 0.5 * (gram + gram.transpose(1, 2))
    ev, U = torch.linalg.eigh(gram)                                   # ascending
    ev, U = ev.flip(-1), U.flip(-1)                                   # descending
    trace = ev.clamp_min(0).sum(-1)
    evm = ev[:, :m].clamp_min(1e-30)
    V = torch.bmm(B.transpose(1, 2), U[:, :, :m].float()) / evm.sqrt().float()[:, None, :]   # [T,D,m]
    eye = torch.eye(m, device=V.device)
    ortho = (V.transpose(1, 2) @ V - eye).abs().amax(dim=(1, 2))
    info = {
        "bandwidth": h.float().cpu(),
        "ess": (ws ** 2 / (w * w).sum(1)).float().cpu(),              # effective neighbours
        "w_min_over_max": (w.min(1).values / w.max(1).values).float().cpu(),
        "explained": (evm.sum(-1) / trace.clamp_min(1e-30)).float().cpu(),
        "ortho_err": ortho.float().cpu(),
    }
    return V, (evm / ws[:, None].double()).float(), info


def tangent(args):
    dev = get_device()
    Xg, xn, _, meta = load_reference(args, dev)
    d = act_dir(args)
    Nq, D = meta["query_shape"]
    T, L = meta["tokens_per_prompt"], meta["layer_idx"]
    Xq = np.memmap(d / f"query_layer{L}.f16.mmap", mode="r", dtype=np.float16, shape=(Nq, D))
    if args.tangent_dim > 0:
        m = args.tangent_dim
    else:
        m = int(round(json.loads((Path(args.output_dir) / "twonn" / "twonn_summary.json").read_text())["d_mle"]))
    k = args.k
    if m >= k:
        warnings.warn(f"m={m} >= k={k}; using m={k - 1}")
        m = k - 1
    m = max(1, m)
    if k < 3 * m:
        warnings.warn(f"k={k} is small relative to m={m}; local covariance will be noisy. Try k >= {4 * m}.")
    out = Path(args.output_dir) / "tangent_bases"
    out.mkdir(parents=True, exist_ok=True)
    mine = list(range(args.rank, Nq // T, args.world_size))
    t0 = time.time()
    for j, p in enumerate(tqdm(mine, desc=f"rank{args.rank} tangent prompts", unit="prompt", disable=False, mininterval=5, dynamic_ncols=False, ascii=True)):
        q = torch.from_numpy(np.asarray(Xq[p * T:(p + 1) * T], dtype=np.float32)).to(dev)
        I, _ = knn_exact(q, Xg, xn, k, chunk=T)                      # query prompts are disjoint from reference
        Nbr = Xg[I]                                                  # [T,k,D]
        V, var, info = kernel_local_pca(q, Nbr, m, args.bandwidth_mult, args.center)
        torch.save({"prompt_index": p, "layer_idx": L, "tangent_dim": m, "k_neighbors": k,
                    "basis": V.half().cpu(), "variances": var.cpu(), **info,
                    "center": args.center, "bandwidth_mult": args.bandwidth_mult,
                    "kernel": "gaussian", "bandwidth_rule": "median_kNN_radius",
                    "knn": "exact_bruteforce_fp32", "skip_tokens": meta["skip_tokens"],
                    "note": "positions < skip_tokens (attention sink) are unreliable"},
                   out / f"prompt_{p:04d}_layer{L}.pt")
        if j % 10 == 0:
            tqdm.write(f"[rank {args.rank}] tangent diagnostics after {j + 1}/{len(mine)} prompts: "
                       f"ESS={info['ess'].mean():.1f}, w_min/max={info['w_min_over_max'].mean():.3f}, "
                       f"explained={info['explained'].mean():.3f}", file=sys.stdout)
        del q, I, Nbr, V
    mark_done(args, "tangent")


# ----------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True,
                   choices=["prep", "extract", "merge", "twonn", "twonn-agg", "tangent"])
    p.add_argument("--split", default="both", choices=["both", "reference", "query"])
    p.add_argument("--rank", type=int, default=env_int("SLURM_PROCID", "SLURM_ARRAY_TASK_ID", default=0))
    p.add_argument("--world-size", type=int, default=env_int("SLURM_NTASKS", default=4))
    p.add_argument("--model-id", default="Qwen/Qwen3.5-9B")
    p.add_argument("--hf-home", default=None)
    p.add_argument("--data-dir", default="./prompt_data")
    p.add_argument("--output-dir", default="./geometry_out")
    p.add_argument("--layer", type=int, default=20)
    p.add_argument("--layer-module-path", default=None)
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--skip-tokens", type=int, default=1, help="drop first positions (attention sink)")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--n-reference", type=int, default=4000)
    p.add_argument("--n-query", type=int, default=1000)
    p.add_argument("--wikitext-config", default="wikitext-2-raw-v1")
    p.add_argument("--twonn-sample-size", type=int, default=50000)
    p.add_argument("--twonn-k", type=int, default=16, help="candidates re-ranked with exact distances")
    p.add_argument("--exclude-same-prompt", type=int, default=1)
    p.add_argument("--search-batch", type=int, default=512)
    p.add_argument("--k", type=int, default=200)
    p.add_argument("--tangent-dim", type=int, default=-1, help="-1: round(TwoNN d_mle)")
    p.add_argument("--bandwidth-mult", type=float, default=1.0)
    p.add_argument("--center", default="mean", choices=["mean", "point"])
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if args.hf_home:
        os.environ["HF_HOME"] = args.hf_home
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    torch.backends.cuda.matmul.allow_tf32 = False          # exact fp32 distances
    torch.backends.cudnn.allow_tf32 = False
    if not (0 <= args.rank < args.world_size):
        raise ValueError("rank must be in [0, world_size)")

    {"prep": prep, "extract": extract, "merge": merge, "twonn": twonn,
     "twonn-agg": twonn_agg, "tangent": tangent}[args.mode](args)


if __name__ == "__main__":
    main()
