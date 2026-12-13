#!/usr/bin/env python3
"""
R-LRP source-to-target Jacobians and categorical-Fisher pullbacks for Qwen3.5-9B.
One process = one GPU. Run one task per node with srun; there is no torch.distributed.

Per prompt p (128 token ids) and source position s (source = output of decoder block SOURCE_LAYER):
    Jbar_s = 1/(T-s) * sum_{t>=s} J^R_{s,t}                                       [d, d]  -> [T,d,d] fp16 .npy
    G_s    = 1/(T-s) * sum_{t>=s} Q_s (J^R_{s,t})^T W C(p_t) W^T J^R_{s,t} Q_s^T   [m, m]  -> [T,m,m] fp32 .pt
    P      = softmax(U z_t) for every prompt position t                               [T,V] -> .npy (optional)
with J^R_{s,t} = d z_t / d x_s, z_t = final RMSNorm output, W = lm_head.weight^T, C(p) = diag(p) - p p^T.

LRP rules follow safety-research/jpp_lens (src/workspace_lens/lrp/lrp.py, "rlens" preset), applied as
there: by DETACHING sub-expressions of the forward graph (not with custom autograd Functions). detach()
also gives a zero tangent in forward mode, so reverse-mode VJPs (Jbar) and forward-mode JVPs (Fisher)
differentiate the very same modified graph and are the same linear map J^R by construction. A runtime
gate checks the duality <J q, v> == <q, J^T v> on the real model.

Differences from the original notebook worker (see the chat reply for the reasons):
  * detach-based rules instead of custom autograd Functions (same values, vmap/JVP-safe)
  * per-source-token tangent basis Q_s (local-PCA bases) or a global Q
  * p_t from fp32 logits; centred two-pass Fisher contraction; TF32 disabled
  * optional fp32 replay of blocks 21..31 (bf16 weights, fp32 activations and tangents)
  * extra gates: rules-are-live, VJP/JVP duality, Jbar-vs-JVP consistency, Fisher PSD
  * token-id prompts (same ids as the geometry pipeline), strided sharding, done-markers
"""
import argparse, importlib.util, json, os, time, traceback, warnings
from pathlib import Path

import numpy as np
import torch


# ----------------------------------------------------------------------------------------------
# LRP surgery (adapted from jpp_lens / R-Lens): value-preserving, detach-based
# ----------------------------------------------------------------------------------------------
def lrp_rmsnorm_forward(self, x):
    """Qwen3_5RMSNorm: (x * rsqrt(mean(x^2)+eps)) * (1+w) with the rsqrt factor detached (LN-rule)."""
    x_f = x.float()
    scale = torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + self.eps).detach()
    return (x_f * scale * (1.0 + self.weight.float())).type_as(x)


def _halve_gradient(x):
    """Forward identity; backward (and forward-mode tangent) scaled by 0.5."""
    return 0.5 * x + 0.5 * x.detach()


def lrp_mlp_forward(self, x):
    """Qwen3_5MLP down(silu(gate(x)) * up(x)) with identity rule on SiLU and half rule on the product."""
    z = self.gate_proj(x)
    act = z * torch.sigmoid(z).detach()              # identity rule: the sigmoid factor is a constant
    product = _halve_gradient(act * self.up_proj(x))  # half rule: split relevance between gate and up
    return self.down_proj(product)


def extract_tensor(out):
    if torch.is_tensor(out):
        return out
    if isinstance(out, (tuple, list)) and out and torch.is_tensor(out[0]):
        return out[0]
    raise TypeError(f"expected tensor module output, got {type(out)}")


def find_backbone(model, n_layers):
    """The unique module that owns the decoder layers and the final norm."""
    hits = []
    for name, mod in model.named_modules():
        layers = getattr(mod, "layers", None)
        if layers is None or not hasattr(mod, "norm"):
            continue
        try:
            ok = len(layers) == n_layers and "DecoderLayer" in type(layers[0]).__name__
        except TypeError:
            ok = False
        if ok:
            hits.append((name, mod))
    if len(hits) != 1:
        raise RuntimeError(f"cannot identify the text backbone; candidates: {[h[0] for h in hits]}")
    return hits[0]


def install_lrp_rules(backbone, source_idx):
    """Patch residual RMSNorms (input/post-attention norms of blocks > source, and the final norm) and the
    gated MLPs of blocks > source. Attention, Gated DeltaNet (incl. its gated norm), q/k norms and all
    linear layers keep ordinary gradients, exactly as in jpp_lens' "rlens" preset."""
    for pkg in ("fla", "causal_conv1d"):
        if importlib.util.find_spec(pkg) is not None:
            raise RuntimeError(f"package `{pkg}` is importable: Gated DeltaNet would use fused kernels that "
                               f"bypass the LRP surgery and have no forward-mode AD. Use a venv without it.")
    report = {"norms": [], "mlps": []}

    def patch(mod, fn):
        object.__setattr__(mod, "forward", fn.__get__(mod, type(mod)))

    for i, layer in enumerate(backbone.layers):
        if i <= source_idx:
            continue
        for attr in ("input_layernorm", "post_attention_layernorm"):
            norm = getattr(layer, attr)
            if type(norm).__name__ != "Qwen3_5RMSNorm":
                raise RuntimeError(f"unexpected norm class {type(norm).__name__} at layer {i}.{attr}")
            patch(norm, lrp_rmsnorm_forward)
            report["norms"].append(f"layers.{i}.{attr}")
        mlp = layer.mlp
        if type(mlp).__name__ != "Qwen3_5MLP" or type(mlp.act_fn).__name__ not in ("SiLU", "SiLUActivation"):
            raise RuntimeError(f"unexpected MLP at layer {i}: {type(mlp).__name__}/{type(mlp.act_fn).__name__}")
        patch(mlp, lrp_mlp_forward)
        report["mlps"].append(f"layers.{i}.mlp")
    if type(backbone.norm).__name__ != "Qwen3_5RMSNorm":
        raise RuntimeError(f"unexpected final norm {type(backbone.norm).__name__}")
    patch(backbone.norm, lrp_rmsnorm_forward)
    report["norms"].append("final_norm")
    n_after = len(backbone.layers) - source_idx - 1
    if len(report["norms"]) != 2 * n_after + 1 or len(report["mlps"]) != n_after:
        raise RuntimeError(f"LRP patch counts wrong: {len(report['norms'])} norms, {len(report['mlps'])} MLPs")
    return report


def rule_live_gate(backbone, source_idx, d, device):
    """Module-level proof that the patches are live: forward values unchanged, backward changed."""
    layer = backbone.layers[source_idx + 1]
    dt = layer.mlp.gate_proj.weight.dtype
    x = torch.randn(1, 8, d, generator=torch.Generator().manual_seed(0)).to(device=device, dtype=dt)
    x[..., 0] *= 30.0                                   # make the RMS-denominator term clearly visible
    mods = {"norm": layer.input_layernorm, "mlp": layer.mlp}

    def run(mod):
        xi = x.clone().requires_grad_(True)
        with torch.enable_grad():
            y = mod(xi)
            v = torch.randn(y.shape, generator=torch.Generator().manual_seed(1)).to(device=device, dtype=y.dtype)
            gr = torch.autograd.grad(y, xi, v)[0]
        return y.detach().float(), gr.float()

    stock = {k: run(m) for k, m in mods.items()}
    report = install_lrp_rules(backbone, source_idx)
    out = {}
    for k, m in mods.items():
        y, gr = run(m)
        y0, g0 = stock[k]
        fwd = ((y - y0).norm() / y0.norm()).item()
        bwd = ((gr - g0).norm() / g0.norm()).item()
        out[k] = {"forward_rel_diff": fwd, "backward_rel_diff": bwd}
        if fwd > 2e-2:
            raise RuntimeError(f"LRP patch changed forward values of {k}: {fwd:.3g}")
        if bwd < 5e-3:
            raise RuntimeError(f"LRP patch of {k} does not change the backward pass ({bwd:.3g}): rules not live")
    return out, report


# ----------------------------------------------------------------------------------------------
# capture the source activation and replay the suffix (blocks source+1 .. end, final norm)
# ----------------------------------------------------------------------------------------------
@torch.no_grad()
def capture(model, backbone, input_ids, source_idx):
    cap = {"kw": {}}
    handles = [
        backbone.layers[source_idx].register_forward_hook(
            lambda m, i, o: cap.__setitem__("src", extract_tensor(o).detach().clone())),
        backbone.norm.register_forward_hook(
            lambda m, i, o: cap.__setitem__("final", extract_tensor(o).detach().clone())),
    ]
    for idx in range(source_idx + 1, len(backbone.layers)):
        def mk(idx):
            def pre(m, args, kwargs):
                cap["kw"][idx] = dict(kwargs)
            return pre
        handles.append(backbone.layers[idx].register_forward_pre_hook(mk(idx), with_kwargs=True))
    try:
        model(input_ids=input_ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    expected = set(range(source_idx + 1, len(backbone.layers)))
    if "src" not in cap or "final" not in cap or set(cap["kw"]) != expected:
        raise RuntimeError("failed to capture the source activation / suffix kwargs")
    return cap


def cast_tree(obj, dtype):
    if torch.is_tensor(obj):
        return obj.to(dtype) if obj.is_floating_point() else obj
    if isinstance(obj, tuple):
        return tuple(cast_tree(o, dtype) for o in obj)
    if isinstance(obj, list):
        return [cast_tree(o, dtype) for o in obj]
    if isinstance(obj, dict):
        return {k: cast_tree(v, dtype) for k, v in obj.items()}
    return obj


def make_suffix_fn(backbone, source_idx, kw, dtype):
    kw = {i: cast_tree(d, dtype) for i, d in kw.items()}

    def suffix_fn(x):
        h = x
        for i in range(source_idx + 1, len(backbone.layers)):
            h = extract_tensor(backbone.layers[i](h, **kw[i]))
        return backbone.norm(h)
    return suffix_fn


class SuffixPrecision:
    """Hold blocks source+1..end and the final norm in fp32 (bf16 -> fp32 is exact, and restoring every
    tensor to its original dtype is lossless)."""
    def __init__(self, backbone, source_idx):
        self.mods = [backbone.layers[i] for i in range(source_idx + 1, len(backbone.layers))] + [backbone.norm]
        self.orig, self.active = {}, False

    def to_fp32(self):
        for mi, m in enumerate(self.mods):
            for n, p in m.named_parameters():
                self.orig[(mi, "p", n)] = p.dtype
            for sn, sub in m.named_modules():
                for bn, b in sub._buffers.items():
                    if b is not None:
                        self.orig[(mi, "b", sn, bn)] = b.dtype
            m.float()
        self.active = True

    def restore(self):
        if not self.active:
            return
        for mi, m in enumerate(self.mods):
            for n, p in m.named_parameters():
                p.data = p.data.to(self.orig[(mi, "p", n)])
            for sn, sub in m.named_modules():
                for bn, b in sub._buffers.items():
                    key = (mi, "b", sn, bn)
                    if b is not None and key in self.orig:
                        sub._buffers[bn] = b.to(self.orig[key])
        self.active = False


class State:
    vjp_batched = True
    jvp_vmap = True


# ----------------------------------------------------------------------------------------------
# Jbar via batched VJPs
# ----------------------------------------------------------------------------------------------
def jbar_vjp(suffix_fn, src, row_batch, out_path, skip_first, state):
    """Jbar_s[j, :] = 1/(T-s) sum_{t>=s} dz_{t,j}/dx_s for every source s >= skip_first.
    File: [T,d,d] fp16 indexed [source, output j, input i]; rows of sources < skip_first stay zero."""
    T, d = src.shape[1], src.shape[2]
    out_path = Path(out_path)
    tmp = out_path.with_name(out_path.stem + ".partial.npy")
    if tmp.exists():
        tmp.unlink()
    mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(T, d, d))
    x = src.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        final = suffix_fn(x)
    scale = (1.0 / (T - torch.arange(T, device=src.device, dtype=torch.float32))).view(1, T, 1)
    ar_T = torch.arange(T, device=src.device)
    max_abs = 0.0
    for r0 in range(0, d, row_batch):
        r1 = min(r0 + row_batch, d)
        n = r1 - r0
        rows = torch.arange(r0, r1, device=src.device)
        grad = None
        if state.vjp_batched:
            try:
                cot = torch.zeros((n, 1, T, d), device=src.device, dtype=final.dtype)
                cot[torch.arange(n, device=src.device)[:, None], 0, ar_T[None, :], rows[:, None]] = 1.0
                grad = torch.autograd.grad(final, x, cot, is_grads_batched=True, retain_graph=True)[0][:, 0]
                del cot
            except Exception as exc:
                print(f"[WARN] batched VJP failed ({str(exc)[:200]}); using sequential VJPs", flush=True)
                state.vjp_batched, grad = False, None
        if grad is None:
            gs = []
            for r in range(r0, r1):
                one = torch.zeros_like(final)
                one[:, :, r] = 1.0
                gs.append(torch.autograd.grad(final, x, one, retain_graph=True)[0][0])
            grad = torch.stack(gs)
        g = grad.float() * scale                                  # [n,T,d]: row j of Jbar_s, divided by (T-s)
        if not torch.isfinite(g).all():
            raise FloatingPointError("non-finite values in Jbar VJP block")
        max_abs = max(max_abs, g.abs().max().item())
        gh = g.half().cpu().numpy()
        for s in range(skip_first, T):
            mm[s, r0:r1, :] = gh[:, s, :]
        del grad, g, gh
        if (r0 // row_batch) % 64 == 0:
            print(f"  Jbar rows {r1}/{d}", flush=True)
    if max_abs > 60000:
        warnings.warn(f"Jbar max |entry| {max_abs:.3g} is close to the fp16 limit")
    mm.flush()
    del mm, final, x
    os.replace(tmp, out_path)
    return {"max_abs_entry": max_abs}


# ----------------------------------------------------------------------------------------------
# Fisher: JVPs + matrix-free categorical contraction
# ----------------------------------------------------------------------------------------------
def jvp_K(suffix_fn, src, s, Qs, lanes, state):
    """K[t', i, :] = J^R_{s, s+t'} q_i for t' = 0..T-s-1. Returns [T-s, m, d] fp32."""
    T, d = src.shape[1], src.shape[2]
    outs = []
    for l0 in range(0, Qs.shape[0], lanes):
        Ql = Qs[l0:l0 + lanes].to(src.dtype)
        n = Ql.shape[0]
        tang = torch.zeros((n, 1, T, d), device=src.device, dtype=src.dtype)
        tang[:, 0, s, :] = Ql
        res = None
        if state.jvp_vmap and n > 1:
            try:
                res = torch.vmap(lambda t: torch.func.jvp(suffix_fn, (src,), (t,))[1])(tang)
            except Exception as exc:
                print(f"[WARN] vmap(jvp) unavailable ({str(exc)[:160]}); using sequential JVPs", flush=True)
                state.jvp_vmap = False
        if res is None:
            res = torch.stack([torch.func.jvp(suffix_fn, (src,), (tang[i],))[1] for i in range(n)])
        outs.append(res[:, 0, s:, :])
    return torch.cat(outs, 0).permute(1, 0, 2).float().contiguous()


@torch.no_grad()
def probs_from_hidden(z, U, chunk):
    """P[v, t] = softmax(U z_t)[v] from fp32 logits. z [T,d], U [V,d] (any float dtype)."""
    V, T = U.shape[0], z.shape[0]
    zt = z.float().T.contiguous()
    lse = torch.full((T,), -float("inf"), device=z.device)
    for v0 in range(0, V, chunk):
        lse = torch.logaddexp(lse, torch.logsumexp(U[v0:v0 + chunk].float() @ zt, dim=0))
    P = torch.empty((V, T), device=z.device, dtype=torch.float32)
    for v0 in range(0, V, chunk):
        P[v0:v0 + chunk] = torch.exp(U[v0:v0 + chunk].float() @ zt - lse[None, :])
    return P


def save_probability_cache(P, out_path, storage_dtype="float32", vocab_chunk=8192):
    """Save every token's output distribution as a [T,V] NumPy array.

    P is [V,T] on the GPU. Vocab chunks are copied to CPU and written into a
    memory-mapped [T,V] file so the full transposed tensor is not duplicated in RAM.
    The temporary file is atomically renamed when complete.
    """
    dtype_map = {"float32": np.float32, "float16": np.float16}
    if storage_dtype not in dtype_map:
        raise ValueError(f"unsupported probability cache dtype: {storage_dtype}")

    V, T = P.shape
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.stem + ".partial.npy")
    if tmp_path.exists():
        tmp_path.unlink()

    mm = np.lib.format.open_memmap(
        tmp_path, mode="w+", dtype=dtype_map[storage_dtype], shape=(T, V)
    )
    for v0 in range(0, V, vocab_chunk):
        v1 = min(v0 + vocab_chunk, V)
        block = P[v0:v1, :].transpose(0, 1).contiguous().cpu().numpy()
        mm[:, v0:v1] = block.astype(dtype_map[storage_dtype], copy=False)
    mm.flush()
    del mm
    os.replace(tmp_path, out_path)
    return {"path": str(out_path), "shape": [T, V], "dtype": storage_dtype}


@torch.no_grad()
def fisher_from_K(K, U, P, chunk):
    """G[t] = K_t^T U^T C(p_t) U K_t with C = diag(p) - p p^T, never forming a V x V matrix.
    Centred two-pass form G = sum_v p_v (a_v - mu)(a_v - mu)^T, a_v = (U K)_v, mu = sum_v p_v a_v:
    symmetric PSD by construction and free of the E[aa^T] - mu mu^T cancellation.
    K [Tp,m,d] fp32, U [V,d], P [V,Tp] fp32. Returns [Tp,m,m] fp32."""
    Tp, m, d = K.shape
    V = U.shape[0]
    Kcat = K.reshape(Tp * m, d).T.contiguous()                    # [d, Tp*m]
    mu = torch.zeros((Tp, m), device=K.device, dtype=torch.float32)
    for v0 in range(0, V, chunk):
        A = (U[v0:v0 + chunk].float() @ Kcat).view(-1, Tp, m)
        mu += torch.einsum("vt,vtm->tm", P[v0:v0 + chunk], A)
    G = torch.zeros((Tp, m, m), device=K.device, dtype=torch.float32)
    for v0 in range(0, V, chunk):
        A = (U[v0:v0 + chunk].float() @ Kcat).view(-1, Tp, m) - mu[None]
        Z = (P[v0:v0 + chunk].clamp_min(0).sqrt()[:, :, None] * A).permute(1, 0, 2)   # [Tp,vc,m]
        G += torch.bmm(Z.transpose(1, 2), Z)
    return 0.5 * (G + G.transpose(1, 2))


def duality_gate(suffix_fn, src, s, seed=0):
    """<J q, v> == <q, J^T v> for the forward-mode and reverse-mode maps of the same patched graph."""
    T, d = src.shape[1], src.shape[2]
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(d, generator=g).to(src.device)
    v = torch.randn(T, d, generator=g).to(src.device)
    tang = torch.zeros((1, T, d), device=src.device, dtype=src.dtype)
    tang[0, s] = q.to(src.dtype)
    u = torch.func.jvp(suffix_fn, (src,), (tang,))[1][0].float()
    x = src.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        y = suffix_fn(x)
        w = torch.autograd.grad(y, x, v[None].to(y.dtype))[0][0].float()
    lhs, rhs = (u * v).sum().item(), (q * w[s]).sum().item()
    return abs(lhs - rhs) / (abs(lhs) + abs(rhs) + 1e-12), lhs, rhs


# ----------------------------------------------------------------------------------------------
# inputs
# ----------------------------------------------------------------------------------------------
def load_prompts(args):
    if args.prompt_file:
        prompt_path = Path(args.prompt_file).expanduser()
    else:
        data_dir = Path(args.data_dir).expanduser()
        prompt_path = data_dir / f"{args.split}.json"
        if not prompt_path.exists():
            candidates = sorted(data_dir.glob(f"{args.split}_*.json"))
            if not candidates:
                raise FileNotFoundError(
                    f"No prompt file found: expected {prompt_path} or "
                    f"{args.split}_*.json under {data_dir}"
                )
            if len(candidates) > 1:
                raise RuntimeError(
                    f"Multiple prompt files match {args.split}_*.json under {data_dir}: "
                    f"{candidates}. Pass --prompt-file explicitly."
                )
            prompt_path = candidates[0]

    if not prompt_path.is_file():
        raise FileNotFoundError(f"Prompt JSON does not exist: {prompt_path}")
    recs = json.loads(prompt_path.read_text())
    if isinstance(recs, dict):                      # {"prompts": [{"id","text","input_ids"}, ...], ...metadata}
        if "prompts" not in recs:
            raise ValueError(f"{prompt_path}: top level is a dict without a 'prompts' key (keys: {list(recs)[:8]})")
        recs = recs["prompts"]
    ids = [r["input_ids"] if isinstance(r, dict) else r for r in recs]
    bad = [i for i, x in enumerate(ids) if not (isinstance(x, list) and x and all(isinstance(t, int) for t in x))]
    if bad:
        raise ValueError(f"{prompt_path}: record {bad[0]} is {type(ids[bad[0]]).__name__}, expected a list of "
                         f"integer token ids (text prompts must be tokenized first, with the same ids that the "
                         f"geometry stage used for the tangent bases)")
    chosen = range(args.first_prompt, min(args.first_prompt + args.n_prompts, len(ids)))
    selected = {i: ids[i] for i in chosen}
    if not selected:
        raise ValueError(
            f"No prompts selected from {prompt_path}: first_prompt={args.first_prompt}, "
            f"n_prompts={args.n_prompts}, dataset_size={len(ids)}"
        )
    print(f"[PROMPTS] file={prompt_path} total={len(ids)} selected={len(selected)}", flush=True)
    return selected


def load_Q(args, p, T, d, device):
    """Rows of Q_s span the tangent space at source token s. Returns [T,m,d] (per_token) or [1,m,d] (global)."""
    if args.q_mode == "per_token":
        f = Path(args.q_dir) / f"prompt_{p:04d}_layer{args.source_layer}.pt"
        B = torch.load(f, map_location="cpu", weights_only=False)["basis"].float()   # [T,d,m] orthonormal columns
        if B.shape[0] != T or B.shape[1] != d:
            raise ValueError(f"{f}: basis shape {tuple(B.shape)} does not match T={T}, d={d}")
        Q = B.transpose(1, 2).contiguous()
    else:
        obj = torch.load(args.q_path, map_location="cpu", weights_only=False)
        if isinstance(obj, dict):
            obj = obj.get("Q", obj.get("basis"))
        Q = obj.float()[None]
    if not torch.isfinite(Q).all():
        raise ValueError("Q contains non-finite values")
    Q = Q.to(device)
    err = (Q @ Q.transpose(1, 2) - torch.eye(Q.shape[1], device=device)).abs().amax().item()
    return Q, err


# ----------------------------------------------------------------------------------------------
# per-prompt processing and main
# ----------------------------------------------------------------------------------------------
def process_prompt(p, ids, cap, backbone, U, args, state, out_dir, gates, first):
    T, d = len(ids), args.d_model
    dev = cap["src"].device
    stem = f"prompt_{p:04d}"
    jpath = out_dir / f"{stem}_Jbar_by_source.npy"
    fpath = out_dir / f"{stem}_Fisher_by_source.pt"
    ppath = out_dir / f"{stem}_probabilities.npy"
    mpath = out_dir / f"{stem}_metadata.json"
    t0 = time.perf_counter()
    dtype = torch.float32 if args.suffix_dtype_used == "float32" else cap["src"].dtype
    src = cap["src"].to(dtype)
    suffix_fn = make_suffix_fn(backbone, args.source_layer, cap["kw"], dtype)
    meta = {
        "prompt_index": p,
        "seq_len": T,
        "suffix_dtype": str(dtype),
        "token_ids": ids,
        "source_layer": args.source_layer,
    }

    if first:
        s_chk = min(max(args.skip_first_source, 1), T - 1)
        rel, lhs, rhs = duality_gate(suffix_fn, src, s_chk)
        tol = 1e-3 if dtype == torch.float32 else 5e-2
        gates["duality"] = {"rel_err": rel, "tol": tol}
        print(f"[DUALITY GATE] <Jq,v>={lhs:.6g} <q,J^T v>={rhs:.6g} rel_err={rel:.3g}", flush=True)
        if rel > tol:
            raise RuntimeError(f"forward-mode and reverse-mode maps disagree (rel {rel:.3g})")

    if args.what in ("both", "jbar"):
        if jpath.exists():
            print(f"[SKIP] Jbar prompt {p} exists", flush=True)
        else:
            meta["jbar"] = jbar_vjp(
                suffix_fn, src, args.jacobian_row_batch, jpath,
                args.skip_first_source, state
            )
            print(f"[JBAR DONE] prompt {p} ({time.perf_counter() - t0:.0f}s)", flush=True)

    # Probabilities are needed by Fisher; optionally save them for Stage 2's
    # source-token Bhattacharyya distances. P contains all T token positions,
    # including positions before skip_first_source.
    need_fisher = args.what in ("both", "fisher")
    need_probabilities = need_fisher or args.cache_probs
    P = None
    if need_probabilities:
        with torch.no_grad():
            z = suffix_fn(src)[0].float()  # [T,d], final-normalized states
            P = probs_from_hidden(z, U, args.vocab_chunk)  # [V,T], fp32 on GPU

        if args.cache_probs:
            if ppath.exists():
                print(f"[SKIP] probability cache prompt {p} exists: {ppath}", flush=True)
                # Existing cache may have another dtype. Record actual dtype from file.
                cached = np.load(ppath, mmap_mode="r")
                meta["probability_cache"] = {
                    "path": ppath.name,
                    "shape": list(cached.shape),
                    "dtype": str(cached.dtype),
                }
                del cached
            else:
                cache_info = save_probability_cache(
                    P, ppath, storage_dtype=args.prob_cache_dtype,
                    vocab_chunk=args.prob_cache_chunk,
                )
                meta["probability_cache"] = {
                    "path": ppath.name,
                    "shape": cache_info["shape"],
                    "dtype": cache_info["dtype"],
                }
                print(
                    f"[PROB CACHE DONE] prompt {p}: shape={cache_info['shape']} "
                    f"dtype={cache_info['dtype']} path={ppath}", flush=True
                )

    if need_fisher:
        Q, orth = load_Q(args, p, T, d, dev)
        m = Q.shape[1]
        meta["Q"] = {"mode": args.q_mode, "m": m, "max_abs_QQt_minus_I": orth}
        if orth > 5e-2:
            warnings.warn(f"Q rows not orthonormal (err {orth:.3g}); G is a Gram matrix in the supplied basis")

        G = torch.zeros((T, m, m), device=dev)
        counts = torch.zeros(T, dtype=torch.int32)
        kbar_err = {}
        Jmm = np.load(jpath, mmap_mode="r") if (first and jpath.exists()) else None
        for s in range(args.skip_first_source, T):
            Qs = Q[s] if Q.shape[0] > 1 else Q[0]
            K = jvp_K(suffix_fn, src, s, Qs, args.jvp_lanes, state)  # [T-s,m,d]
            Gs = fisher_from_K(K, U, P[:, s:], args.vocab_chunk)   # [T-s,m,m]
            if not torch.isfinite(Gs).all():
                raise FloatingPointError(f"non-finite Fisher at source {s}")
            G[s] = Gs.mean(0)
            counts[s] = T - s
            if Jmm is not None and s in (args.skip_first_source, T // 2, T - 1):
                Jbar_s = torch.from_numpy(np.asarray(Jmm[s], dtype=np.float32)).to(dev)
                ref = (Jbar_s @ Qs.T).T
                kbar = K.mean(0)
                kbar_err[s] = ((kbar - ref).norm() / kbar.norm().clamp_min(1e-12)).item()
            if (s + 1) % 16 == 0 or s == T - 1:
                print(f"  Fisher sources {s + 1}/{T} ({time.perf_counter() - t0:.0f}s)", flush=True)

        if kbar_err:
            gates["jbar_vs_jvp"] = kbar_err
            print(f"[JBAR-vs-JVP GATE] relative errors {kbar_err}", flush=True)
            if max(kbar_err.values()) > 5e-2:
                raise RuntimeError(f"Jbar (VJP) and mean-over-targets JVP disagree: {kbar_err}")
        ev = torch.linalg.eigvalsh(G[args.skip_first_source:].double())
        meta["fisher_min_eig_ratio"] = (ev[:, 0] / ev[:, -1].clamp_min(1e-30)).min().item()
        tmp = fpath.with_suffix(".pt.tmp")
        torch.save(
            {
                "G_by_source": G.cpu(),
                "counts_by_source": counts,
                "formula": "mean_{t>=s} Q_s J_R[s,t]^T W C(p_t) W^T J_R[s,t] Q_s^T",
            },
            tmp,
        )
        os.replace(tmp, fpath)
        print(f"[FISHER DONE] prompt {p} saved {fpath}", flush=True)

    meta.update({
        "elapsed_seconds": time.perf_counter() - t0,
        "vjp_batched": state.vjp_batched,
        "jvp_vmap": state.jvp_vmap,
        "gates": gates,
        "host": os.uname().nodename,
    })
    mpath.write_text(json.dumps(meta))
    print(f"[DONE] prompt {p} in {meta['elapsed_seconds']:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--hf-home", default=None)
    ap.add_argument("--data-dir", default=None, help="directory containing <split>.json (fallback)")
    ap.add_argument("--prompt-file", default=None, help="explicit JSON file containing token-id prompts")
    ap.add_argument("--split", default="query")
    ap.add_argument("--first-prompt", type=int, default=0)
    ap.add_argument("--n-prompts", type=int, default=100)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--source-layer", type=int, default=20)
    ap.add_argument("--q-mode", choices=["per_token", "global"], default="per_token")
    ap.add_argument("--q-dir", default=None, help="dir with prompt_XXXX_layer20.pt tangent bases (per_token)")
    ap.add_argument("--q-path", default=None, help="[m,d] tensor (global)")
    ap.add_argument("--what", choices=["both", "jbar", "fisher"], default="both")
    ap.add_argument("--skip-first-source", type=int, default=1, help="drop attention-sink source token(s)")
    ap.add_argument("--jacobian-row-batch", type=int, default=8)
    ap.add_argument("--jvp-lanes", type=int, default=8)
    ap.add_argument("--vocab-chunk", type=int, default=8192)
    ap.add_argument("--cache-probs", action="store_true", help="save output probabilities for every token position")
    ap.add_argument("--prob-cache-dtype", choices=["float32", "float16"], default="float32")
    ap.add_argument("--prob-cache-chunk", type=int, default=8192)
    ap.add_argument("--suffix-dtype", choices=["auto", "float32", "bfloat16"], default="auto")
    ap.add_argument("--rank", type=int, default=int(os.environ.get("SLURM_PROCID", "0")))
    ap.add_argument("--world-size", type=int, default=int(os.environ.get("SLURM_NTASKS", "1")))
    args = ap.parse_args()
    if args.hf_home:
        os.environ["HF_HOME"] = args.hf_home
    if not args.prompt_file and not args.data_dir:
        raise SystemExit("provide --prompt-file or --data-dir")
    if args.what in ("both", "fisher") and args.q_mode == "per_token" and not args.q_dir:
        raise SystemExit("--q-dir is required for --q-mode per_token")
    if args.cache_probs and args.what == "jbar":
        print("[INFO] caching probabilities requires an extra suffix forward; no Fisher matrix will be computed", flush=True)
    torch.backends.cuda.matmul.allow_tf32 = False       # exact fp32 in the Fisher contractions
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cuda:0")

    prompts = load_prompts(args)
    mine = [p for p in sorted(prompts) if p % args.world_size == args.rank]
    out_dir = Path(args.output_dir) / f"node_{args.rank}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[START] rank {args.rank}/{args.world_size} host={os.uname().nodename} "
          f"gpu={torch.cuda.get_device_name(0)} prompts={len(mine)}", flush=True)
    def prompt_complete(prompt_idx):
        stem = f"prompt_{prompt_idx:04d}"
        meta_file = out_dir / f"{stem}_metadata.json"
        if not meta_file.exists():
            return False
        if args.what in ("both", "jbar") and not (out_dir / f"{stem}_Jbar_by_source.npy").exists():
            return False
        if args.what in ("both", "fisher") and not (out_dir / f"{stem}_Fisher_by_source.pt").exists():
            return False
        if args.cache_probs and not (out_dir / f"{stem}_probabilities.npy").exists():
            return False
        return True

    todo = [p for p in mine if not prompt_complete(p)]
    if not todo:
        print("[NOTHING TO DO] all requested outputs already exist", flush=True)
        done_dir = Path(args.output_dir) / "done"
        done_dir.mkdir(parents=True, exist_ok=True)
        (done_dir / f"rlrp_rank{args.rank}").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
        return

    from transformers import AutoModelForImageTextToText
    kw = dict(device_map={"": 0}, low_cpu_mem_usage=True)
    try:
        model = AutoModelForImageTextToText.from_pretrained(args.model_id, dtype=torch.bfloat16, **kw)
    except TypeError:
        model = AutoModelForImageTextToText.from_pretrained(args.model_id, torch_dtype=torch.bfloat16, **kw)
    model.eval()
    for prm in model.parameters():
        prm.requires_grad_(False)
    cfg = getattr(model.config, "text_config", model.config)
    args.d_model, n_layers = int(cfg.hidden_size), int(cfg.num_hidden_layers)
    bname, backbone = find_backbone(model, n_layers)
    U = model.get_output_embeddings().weight                      # [V, d] = W^T
    print(f"[MODEL] backbone={bname} layers={n_layers} d={args.d_model} V={U.shape[0]} "
          f"layer{args.source_layer}={backbone.layers[args.source_layer].block_type}", flush=True)

    gates = {}
    first_ids = torch.tensor([prompts[todo[0]]], device=dev)
    stock = capture(model, backbone, first_ids, args.source_layer)
    live, report = rule_live_gate(backbone, args.source_layer, args.d_model, dev)
    gates["rules_live"], gates["patched"] = live, {k: len(v) for k, v in report.items()}
    print(f"[RULES LIVE] {live} patched={gates['patched']}", flush=True)
    patched = capture(model, backbone, first_ids, args.source_layer)
    fwd = ((patched["final"].float() - stock["final"].float()).norm() / stock["final"].float().norm()).item()
    gates["model_forward_rel_diff"] = fwd
    print(f"[FORWARD GATE] patched vs stock final hidden, rel diff {fwd:.3g}", flush=True)
    if fwd > 2e-2:
        raise RuntimeError("patched forward differs from stock forward")
    del stock, patched

    # phase A: bf16 forward for every local prompt (cheap); phase B: gradients with the chosen suffix precision
    caps = {p: capture(model, backbone, torch.tensor([prompts[p]], device=dev), args.source_layer) for p in todo}
    sp = SuffixPrecision(backbone, args.source_layer)
    args.suffix_dtype_used = "bfloat16"
    c0 = caps[todo[0]]
    if args.suffix_dtype in ("auto", "float32"):
        try:
            sp.to_fp32()
            with torch.no_grad():
                z = make_suffix_fn(backbone, args.source_layer, c0["kw"], torch.float32)(c0["src"].float())
            rel = ((z - c0["final"].float()).norm() / c0["final"].float().norm()).item()
            gates["suffix_replay_fp32_rel"] = rel
            print(f"[SUFFIX REPLAY fp32] rel diff vs bf16 forward {rel:.3g}", flush=True)
            if rel > 5e-2:
                raise RuntimeError(f"fp32 replay deviates from the captured forward ({rel:.3g})")
            args.suffix_dtype_used = "float32"
        except Exception as exc:
            sp.restore()
            torch.cuda.empty_cache()
            if args.suffix_dtype == "float32":
                raise
            print(f"[WARN] fp32 suffix unavailable ({str(exc)[:200]}); falling back to bf16", flush=True)
    if args.suffix_dtype_used == "bfloat16":
        with torch.no_grad():
            z = make_suffix_fn(backbone, args.source_layer, c0["kw"], c0["src"].dtype)(c0["src"])
        rel = ((z.float() - c0["final"].float()).norm() / c0["final"].float().norm()).item()
        gates["suffix_replay_bf16_rel"] = rel
        print(f"[SUFFIX REPLAY bf16] rel diff {rel:.3g}", flush=True)
        if rel > 1e-2:
            raise RuntimeError(f"bf16 suffix replay does not reproduce the forward pass ({rel:.3g})")

    state = State()
    for i, p in enumerate(todo):
        try:
            process_prompt(p, prompts[p], caps[p], backbone, U, args, state, out_dir, gates, first=(i == 0))
        except Exception:
            print(f"[FAILED] prompt {p}", flush=True)
            traceback.print_exc()
            raise
        caps.pop(p, None)
        torch.cuda.empty_cache()
    sp.restore()
    done = Path(args.output_dir) / "done"
    done.mkdir(parents=True, exist_ok=True)
    (done / f"rlrp_rank{args.rank}").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    print(f"[FINISHED] rank {args.rank}", flush=True)


if __name__ == "__main__":
    main()
