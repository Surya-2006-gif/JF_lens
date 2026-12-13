#!/usr/bin/env python
"""Stage 3: combine the Stage-2 expert Jacobians into ONE weighted Jacobian per method and evaluate them
with the jpp_lens (J++ lens) evaluation code, on Qwen3.5-9B.

What it does (one GPU, one process, resumable):
  convert   Stage-2 experts [8,4096,4096] (target = POST-final-norm state z) -> the repo's convention
            (target = PRE-final-norm residual): J_pre = diag(1/g) J_post, g = final-norm gain.
            Exact, because z = g * h * r with r (the rms scale) detached by the LN rule, and the repo's
            readout is  unembed(J_pre x) = W_U (g * (J_pre x)) / rms  ~  W_U (J_post x)  (rank-equivalent).
  grade     Which readout-eval items Qwen3.5-9B answers correctly (the repo ships this only for Qwen3.6-27B).
  weights   Learn the 8 expert weights per method on the fit split of the eval items (repo's
            ExpertWeightingFitter, objective = macro recall@10), for several split seeds.
  eval      Readout recall@k on the held-out split for: logit lens, global-average Jacobian (baseline),
            per method {uniform-weight experts, learned-weight experts}.
  probe     The repo's causal probe-swap eval for the same lenses.
  diag      Jacobian diagnostics (expert cosine similarity, norms, singular values).
Only layer 20 exists in our fit, so every score is "recall@k at layer 20" (the paper takes the best of 7 layers).
"""
import argparse, copy, json, os, sys, time, typing, datetime
from pathlib import Path

# ---- Python 3.10 shims: the repo targets 3.12 but only needs these two names from 3.11 ----
if not hasattr(datetime, "UTC"):
    datetime.UTC = datetime.timezone.utc
if not hasattr(typing, "Self"):
    import typing_extensions
    typing.Self = typing_extensions.Self

import numpy as np
import torch

METHODS = ["bhattacharyya", "fisher", "euclid"]
PASS_KS = [1, 3, 5, 10, 20, 50, 100]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def add_repo(repo_dir):
    repo = Path(repo_dir).resolve()
    sys.path.insert(0, str(repo / "src"))
    os.chdir(repo)                                    # the repo reads data/ by relative path
    return repo


# =============================================================================================
# convention conversion
# =============================================================================================
@torch.no_grad()
def final_norm_gain(model):
    """Per-dimension gain g of the final RMSNorm, exactly, in fp32 (Qwen3.5 stores 1+w; others store w)."""
    norm = copy.deepcopy(model._final_norm).float().cpu()
    d = model.d_model
    eps = getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6))
    y = norm(torch.ones(1, d)).float()[0] * (1.0 + eps) ** 0.5
    # verify against a random vector:  norm(x) == g * x / sqrt(mean(x^2)+eps)
    x = torch.randn(3, d)
    ref = y * x / (x.pow(2).mean(-1, keepdim=True) + eps).sqrt()
    err = ((norm(x) - ref).abs().max() / ref.abs().max()).item()
    assert err < 1e-4, f"final-norm gain extraction failed ({err:.2e})"
    return y


def to_prenorm(J_post, g):
    """J_post [..., F, N] (rows = post-norm output dims)  ->  J_pre = diag(1/g) J_post."""
    return J_post / g.to(J_post.dtype)[:, None]


def build_expert_jacobians(experts_post, counts, pooled_post, g, layer, config, min_kept=50):
    from workspace_lens.fitting.condense_experts.expert_jacobians import ExpertJacobians
    E = experts_post.shape[0]
    pooled = to_prenorm(pooled_post.float(), g)
    experts = experts_post.float() / g[None, :, None]
    fallback = torch.as_tensor(np.asarray(counts) < min_kept)
    for e in torch.nonzero(fallback).flatten().tolist():
        experts[e] = pooled                                       # repo semantics: tiny expert -> pooled Jacobian
    cnt = torch.as_tensor(np.asarray(counts), dtype=torch.long)
    return ExpertJacobians(
        experts_L_dict_EFN={layer: experts}, pooled_jacobian_L_dict_FN={layer: pooled},
        position_counts_L_dict_E={layer: cnt}, weight_sums_L_dict_E={layer: cnt.float()},
        fallback_L_dict_Bool_E={layer: fallback}, config=config, min_kept_positions=min_kept)


def make_config(args, d, n_experts, n_prompts):
    from workspace_lens.config import LensConfig
    return LensConfig(hf_model_name=args.model_id, checkpoint_name="stage2", lens_type="jacobian",
                      source_layers=[args.layer], d_model=d, num_prompts_trained_on=n_prompts, num_clusters=n_experts,
                      lrp_mode="rlens", skip_first_n_positions=1, max_seq_len=128, relative_end_transport_layer=-1,
                      checkpoint_every_n_prompts=None)


def conversion_gate(model, J_post_ref, J_pre_ref, layer, prompts, tol=0.98):
    """On real residuals: the repo's readout of J_pre and a plain lm_head readout of J_post must agree."""
    from workspace_lens.utils import record_activations
    W = model._lm_head.weight
    cos = []
    for p in prompts:
        _, act = record_activations(model, p, 128, [layer])
        x = act[layer][-3:].float().to(J_pre_ref.device)
        a = model.unembed(x @ J_pre_ref.T).float()
        b = (x @ J_post_ref.T).to(W.dtype).to(W.device) @ W.T
        b = b.float()
        a, b = a - a.mean(-1, keepdim=True), b - b.mean(-1, keepdim=True)
        cos.append(torch.nn.functional.cosine_similarity(a, b.to(a.device), dim=-1).mean().item())
    c = float(np.mean(cos))
    log(f"[CONVERSION GATE] cosine(unembed(J_pre x), lm_head(J_post x)) = {c:.5f}")
    if c < tol:
        raise RuntimeError(f"pre/post-norm conversion gate failed (cos {c:.4f})")
    return c


# =============================================================================================
# lens sets
# =============================================================================================
def logit_lens(model, args):
    from workspace_lens.config import LensConfig
    from workspace_lens.lenses.logit_lens import LogitLens
    return LogitLens(source_layers=[args.layer], config=LensConfig(
        hf_model_name=args.model_id, checkpoint_name="logit", lens_type="logit", d_model=model.d_model))


def grade_items(model, args, out_dir):
    """Per-model correctness CSV (the repo ships it only for Qwen3.6-27B)."""
    from lens_evals.readout_evals.readout_eval_items import MACRO_EVALS, load_readout_eval_items
    from lens_evals.readout_evals.readout_evals import ReadoutEvalRunner
    path = Path(out_dir) / "model_correctness.csv"
    if path.exists():
        return str(path)
    items = load_readout_eval_items("data/jlens/evaluations", slugs=MACRO_EVALS)
    runner = ReadoutEvalRunner(model, {}, layers=[args.layer], max_seq_len=512)
    df = runner.grade_model_correctness(items, hf_model_name=args.model_id)
    df.to_csv(path, index=False)
    log(f"[GRADE] {int((df[args.model_id] == True).sum())} correct, {int(df[args.model_id].isna().sum())} ungradeable "
        f"(always kept) of {len(df)} items")
    return str(path)


def load_items(model, args, correctness_csv):
    from lens_evals.readout_evals.readout_eval_items import (
        load_recipe_items, load_readout_eval_items, non_semantic_token_ids)
    from lens_evals.readout_evals.readout_evals import ReadoutEvalRunner
    from workspace_lens.utils import vocab_size_of
    items = load_recipe_items(data_dir="data/jlens/evaluations", correctness_csv=correctness_csv, hf_model_name=args.model_id)
    runner = ReadoutEvalRunner(model, {}, layers=[args.layer], max_seq_len=512)
    scoreable = runner.scoreable_items(items)
    excluded = non_semantic_token_ids(model.tokenizer, vocab_size=vocab_size_of(model),
                                      items=load_readout_eval_items("data/jlens/evaluations"))
    return scoreable, excluded


# =============================================================================================
# weights + evaluation (one split seed)
# =============================================================================================
def fit_and_eval_seed(model, args, seed, items, excluded, ej_by_method, baseline_lens, residuals, out_dir, logit):
    import pandas as pd
    from lens_evals.readout_evals.readout_eval_items import split_fitting_items
    from lens_evals.readout_evals.readout_eval_scoring import pass_at_k_by_weighting
    from lens_evals.readout_evals.readout_evals import ReadoutEvalRunner
    from workspace_lens.fitting.condense_experts.fitter import CondenseConfig, ExpertWeightingFitter

    sd = Path(out_dir) / "eval" / f"seed{seed}"; sd.mkdir(parents=True, exist_ok=True)
    if (sd / "pass.csv").exists() and not args.force:
        log(f"[SEED {seed}] already done"); return
    fit_items, held = split_fitting_items(items, seed=seed, fit_fraction=args.fit_fraction)
    (sd / "split.json").write_text(json.dumps({"fit": [[i.eval_slug, i.name] for i in fit_items],
                                              "held_out": [[i.eval_slug, i.name] for i in held]}))
    log(f"[SEED {seed}] fit items {len(fit_items)}, held-out {len(held)}")
    lenses = {"logit": logit, "baseline_global": baseline_lens}
    cc = CondenseConfig(pass_k=10, top_n=3, steps=args.steps)
    for m, ej in ej_by_method.items():
        fitter = ExpertWeightingFitter(model, ej, residuals, excluded_token_ids=excluded)
        single = fitter.single_expert_pass_scores([args.layer], item_names=[i.name for i in fit_items])[args.layer]
        weighting = fitter.fit([args.layer], item_names=[i.name for i in fit_items], condense_config=cc)
        w = weighting.weights_L_dict_E[args.layer]
        lw = weighting.learned_weights_L_dict[args.layer]
        weighting.save(sd / f"{m}_expert_weights.json")
        (sd / f"{m}_weights_summary.json").write_text(json.dumps({
            "weights_unit_l2": w.tolist(), "signed_shares": lw.signed_shares_E().tolist(),
            "train_macro_recall_at_10": lw.train_macro_pass, "init": lw.init_name, "step": lw.step,
            "single_expert_recall_at_10": single.tolist(),
            "cluster_counts": ej.position_counts_L_dict_E[args.layer].tolist(),
            "fallback": ej.fallback_L_dict_Bool_E[args.layer].tolist()}, indent=1))
        lenses[f"{m}_weighted"] = ej.combine({args.layer: w}, checkpoint_name=f"{m}_weighted")
        lenses[f"{m}_uniform"] = ej.combine({args.layer: torch.ones(ej.num_experts)}, checkpoint_name=f"{m}_uniform")
        log(f"[SEED {seed}] {m}: train recall@10 {lw.train_macro_pass:.3f}, weights(L1) "
            f"{np.round(lw.signed_shares_E().numpy(), 2).tolist()}")
        del fitter
        if seed == args.primary_seed:
            ld = Path(out_dir) / "lenses"; ld.mkdir(exist_ok=True)
            lenses[f"{m}_weighted"].save(str(ld / f"{m}_weighted_lens.pt"), dtype=torch.float32)
    runner = ReadoutEvalRunner(model, lenses, layers=[args.layer], max_seq_len=512, excluded_token_ids=excluded)
    ranks = runner.run(held)
    pas = pass_at_k_by_weighting(ranks, PASS_KS)
    ranks.to_csv(sd / "ranks.csv", index=False); pas.to_csv(sd / "pass.csv", index=False)
    (sd / "dropped_intermediates.json").write_text(json.dumps([list(x) for x in runner.dropped_intermediates]))
    per = pas[(pas["eval"] != "macro") & (pas["weighting"] == "item") & (pas["k"] == 10)]
    mac = per.groupby("lens")["pass_at_k"].mean()          # mean over the evals that have items (the repo's macro is NaN if one is empty)
    log(f"[SEED {seed}] held-out mean recall@10 over {per['eval'].nunique()} evals:\n{mac.round(3).to_string()}")
    return lenses


# =============================================================================================
def load_stage2(args):
    root = Path(args.stage2_dir)
    exp, cnt = {}, {}
    for m in METHODS:
        exp[m] = torch.from_numpy(np.load(root / m / "expert_jacobians_fp32.npy"))
        cnt[m] = json.loads((root / m / "report.json").read_text())["experts"]["cluster_counts"]
    base = torch.from_numpy(np.load(root / "baseline" / "expert_jacobians_fp32.npy"))[0]
    return exp, cnt, base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-dir", required=True)
    ap.add_argument("--stage2-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model-id", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--hf-home", default=None)
    ap.add_argument("--layer", type=int, default=20)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--primary-seed", type=int, default=0)
    ap.add_argument("--fit-fraction", type=float, default=0.2)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--n-prompts", type=int, default=100)
    ap.add_argument("--steps-to-run", default="all", help="comma list of: weights,probe,diag (weights = grade+fit+eval)")
    ap.add_argument("--probe-scales", default="0.5,1,2,4")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.hf_home:
        os.environ["HF_HOME"] = args.hf_home
    add_repo(args.repo_dir)
    out_dir = Path(args.out_dir).resolve(); out_dir.mkdir(parents=True, exist_ok=True)
    todo = {"weights", "probe", "diag"} if args.steps_to_run == "all" else set(args.steps_to_run.split(","))
    torch.backends.cuda.matmul.allow_tf32 = False

    from transformers import AutoModelForImageTextToText, AutoTokenizer
    import jlens
    t0 = time.time()
    hf = AutoModelForImageTextToText.from_pretrained(args.model_id, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    model = jlens.from_hf(hf, AutoTokenizer.from_pretrained(args.model_id))
    log(f"[MODEL] {model} loaded in {time.time() - t0:.0f}s")
    run_all(model, args, out_dir, todo)


def run_all(model, args, out_dir, todo):
    """Everything after the model is loaded (the tests call this with a tiny model)."""
    import pandas as pd
    from lens_evals.readout_evals.readout_evals import ReadoutEvalRunner
    from workspace_lens.lenses.jacobian_lens import JacobianLens
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    d = model.d_model
    exp_post, counts, base_post = load_stage2(args)
    g = final_norm_gain(model)
    log(f"[CONVERT] final-norm gain g: min|g|={g.abs().min():.3g} median={g.abs().median():.3g} max={g.abs().max():.3g}; "
        f"experts post-norm -> pre-norm (J_pre = diag(1/g) J_post)")
    if g.abs().min() < 1e-3:
        log("[WARN] some gains are tiny; J_pre has large rows in those dims (readout is unaffected: they are multiplied by g again)")
    cfg = make_config(args, d, exp_post[METHODS[0]].shape[0], args.n_prompts)
    ej_by_method = {m: build_expert_jacobians(exp_post[m], counts[m], base_post, g, args.layer, cfg) for m in METHODS}
    baseline_lens = next(iter(ej_by_method.values())).pooled_lens(checkpoint_name="baseline_global")
    for m, ej in ej_by_method.items():
        fb = ej.fallback_L_dict_Bool_E[args.layer].tolist()
        if any(fb):
            log(f"[WARN] {m}: experts with <{ej.min_kept_positions} nodes replaced by the global Jacobian: {fb}")
    logit = logit_lens(model, args)

    corr = grade_items(model, args, out_dir)
    items, excluded = load_items(model, args, corr)
    log(f"[ITEMS] {len(items)} scoreable items; per eval: {pd.Series([i.eval_slug for i in items]).value_counts().to_dict()}; "
        f"{len(excluded)} non-semantic tokens excluded from readout")
    dev = torch.device(model.input_device)
    sample_prompts = [i.prompt for i in items[:4]]
    conversion_gate(model, base_post.float().to(dev), (base_post.float() / g[:, None]).to(dev), args.layer, sample_prompts)

    if "weights" in todo:
        runner = ReadoutEvalRunner(model, {}, layers=[args.layer], max_seq_len=512)
        residuals = runner.record_residuals(items, cache_path=str(out_dir / "residuals_cache.pt"), hf_model_name=args.model_id)
        lenses = None
        for s in [int(x) for x in args.seeds.split(",")]:
            r = fit_and_eval_seed(model, args, s, items, excluded, ej_by_method, baseline_lens, residuals, out_dir, logit)
            if s == args.primary_seed and r is not None:
                lenses = r
        # post-norm (Stage-1 basis) copies of the weighted Jacobians, for use outside the repo
        ld = out_dir / "lenses"; ld.mkdir(exist_ok=True)
        for m in METHODS:
            wf = out_dir / "eval" / f"seed{args.primary_seed}" / f"{m}_weights_summary.json"
            if wf.exists():
                w = torch.tensor(json.loads(wf.read_text())["weights_unit_l2"])
                ex_eff = exp_post[m].float().clone()                 # same fallback rule as the lens (tiny expert -> global)
                for e in torch.nonzero(ej_by_method[m].fallback_L_dict_Bool_E[args.layer]).flatten().tolist():
                    ex_eff[e] = base_post.float()
                J = torch.einsum("e,eij->ij", w, ex_eff)
                np.save(ld / f"{m}_weighted_J_stage1basis_fp32.npy", J.numpy())
                lens_f = ld / f"{m}_weighted_lens.pt"
                if lens_f.exists():
                    Jp = torch.load(lens_f, map_location="cpu", weights_only=True)["parameters"]["jacobians"][args.layer].float()
                    rel = ((Jp * g[:, None] - J).norm() / J.norm()).item()
                    log(f"[CHECK] {m}: diag(g) J_pre vs sum_e w_e J_post rel diff {rel:.2e}")
                    assert rel < 1e-5
        np.save(ld / "baseline_global_J_stage1basis_fp32.npy", base_post.float().numpy())

    def load_primary_lenses():
        ld = out_dir / "lenses"
        lenses = {"logit": logit, "baseline_global": baseline_lens}
        from workspace_lens.lenses.base_lens import BaseLens
        for m in METHODS:
            lenses[f"{m}_weighted"] = BaseLens.load(str(ld / f"{m}_weighted_lens.pt"))
            lenses[f"{m}_uniform"] = ej_by_method[m].combine({args.layer: torch.ones(ej_by_method[m].num_experts)},
                                                             checkpoint_name=f"{m}_uniform")
        return lenses

    if "probe" in todo:
        from lens_evals.causal_evals import probe_swap_success_table, run_probe_swap
        from lens_evals.causal_evals.probe_swap import best_scale_rows
        lenses = load_primary_lenses()
        scales = [float(x) for x in args.probe_scales.split(",")]
        t0 = time.time()
        trials, dropped = run_probe_swap(model, lenses, layers=[args.layer], scales=scales, max_seq_len=512)
        if len(trials) == 0 or "variant" not in trials.columns:
            log(f"[PROBE] no usable trials (dropped concepts: {len(dropped)}); skipping probe-swap")
            todo = todo - {"probe"}
            succ = None
        else:
            succ = probe_swap_success_table(trials)
    if "probe" in todo:
        pd_dir = out_dir / "probe_swap"; pd_dir.mkdir(exist_ok=True)
        trials.to_csv(pd_dir / "trials.csv", index=False); succ.to_csv(pd_dir / "success.csv", index=False)
        best_scale_rows(succ).to_csv(pd_dir / "best_scale.csv", index=False)
        log(f"[PROBE] done in {time.time() - t0:.0f}s\n{best_scale_rows(succ).to_string(index=False)}")

    if "diag" in todo:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        diag = {}
        for m in METHODS:
            X = exp_post[m].float().to(dev).reshape(exp_post[m].shape[0], -1)
            B = base_post.float().to(dev).reshape(-1)
            Xn = X / X.norm(dim=1, keepdim=True).clamp_min(1e-30)
            diag[f"{m}_expert_cos"] = (Xn @ Xn.T).cpu().numpy()
            diag[f"{m}_expert_cos_to_global"] = (Xn @ (B / B.norm())).cpu().numpy()
            diag[f"{m}_expert_fro"] = X.norm(dim=1).cpu().numpy()
        diag["global_fro"] = np.array([base_post.float().norm().item()])
        ld = out_dir / "lenses"
        for name in ["baseline_global"] + [f"{m}_weighted" for m in METHODS]:
            if name == "baseline_global":
                J = baseline_lens.jacobians_L_dict_FN[args.layer]
            else:
                f = ld / f"{name}_lens.pt"
                if not f.exists():
                    continue
                J = torch.load(f, map_location="cpu", weights_only=True)["parameters"]["jacobians"][args.layer].float()
            diag[f"svals_{name}"] = torch.linalg.svdvals(J.to(dev)).cpu().numpy()
        np.savez(out_dir / "diagnostics.npz", **diag)
        log("[DIAG] saved diagnostics.npz")
    (out_dir / "stage3_done").write_text(time.strftime("%F %T"))
    log("[DONE]")


if __name__ == "__main__":
    main()
