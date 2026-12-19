#!/usr/bin/env python
"""Stage 3b: score control partitions with the IDENTICAL weight-learning + readout evaluation as Stage 3.

For every partition name (a directory `stage2_dir/<name>/` holding 8 experts, see stage2b_controls.py) and every unit:
  protocol split : unit = split seed s. Fit weights on the fit split, score the held-out split. (same splits as Stage 3)
  protocol loto  : unit = task a.      Fit weights on items of the OTHER tasks (subsampled to --loto-max-fit),
                                       score every item of task a. Tests transfer to an unseen task family.
Outputs (resumable; one csv per name x unit): out_dir/<protocol>/<name>/<unit>_ranks.csv, <unit>_weights.json
and out_dir/<protocol>/_reference/<unit>_ranks.csv for the logit lens and the global-average Jacobian.
Rank files have columns: eval, lens, item, intermediate, layer, rank, n_candidates (lens = <name> or logit/baseline_global).
"""
import argparse, json, os, shutil, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch
import stage3_worker as S3
from stage3_worker import log


def pick_names(args):
    root = Path(args.stage2_dir)
    if args.names != "auto":
        return [n for n in args.names.split(",") if n]
    names = sorted(p.name for p in root.iterdir()
                   if (p / "expert_jacobians_fp32.npy").exists() and p.name not in ("baseline", "common"))
    return names


def loto_names(names, n_rand):
    keep, seen = [], {}
    for n in names:
        if n.startswith("rand_"):
            base = n.rsplit("_", 1)[0]
            seen[base] = seen.get(base, 0) + 1
            if seen[base] > n_rand:
                continue
        keep.append(n)
    return keep


def fit_lens(model, args, ej, residuals, excluded, fit_items, name, cc):
    from workspace_lens.fitting.condense_experts.fitter import ExpertWeightingFitter
    fitter = ExpertWeightingFitter(model, ej, residuals, excluded_token_ids=excluded)
    names = [i.name for i in fit_items]
    single = fitter.single_expert_pass_scores([args.layer], item_names=names)[args.layer]
    weighting = fitter.fit([args.layer], item_names=names, condense_config=cc)
    w = weighting.weights_L_dict_E[args.layer]
    lw = weighting.learned_weights_L_dict[args.layer]
    info = {"weights_unit_l2": w.tolist(), "signed_shares": lw.signed_shares_E().tolist(),
            "train_macro_recall_at_10": lw.train_macro_pass, "init": lw.init_name, "step": lw.step,
            "single_expert_recall_at_10": single.tolist(), "n_fit_items": len(fit_items),
            "cluster_counts": ej.position_counts_L_dict_E[args.layer].tolist(),
            "fallback": ej.fallback_L_dict_Bool_E[args.layer].tolist()}
    del fitter
    return ej.combine({args.layer: w}, checkpoint_name=name), info


def run(model, args, out_dir):
    import pandas as pd
    from lens_evals.readout_evals.readout_eval_items import split_fitting_items
    from lens_evals.readout_evals.readout_evals import ReadoutEvalRunner
    from workspace_lens.fitting.condense_experts.fitter import CondenseConfig
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "done_controls").unlink(missing_ok=True)   # a stale marker must not look like a finished run
    if args.share_dir:                                   # reuse Stage-3 grading and residual cache (saves a model pass)
        for f in ("model_correctness.csv", "residuals_cache.pt"):
            if (Path(args.share_dir) / f).exists() and not (out_dir / f).exists():
                shutil.copy(Path(args.share_dir) / f, out_dir / f)
    d = model.d_model
    g = S3.final_norm_gain(model)
    base_post = torch.from_numpy(np.load(Path(args.stage2_dir) / "baseline" / "expert_jacobians_fp32.npy"))[0]
    corr = S3.grade_items(model, args, out_dir)
    items, excluded = S3.load_items(model, args, corr)
    tasks = sorted({i.eval_slug for i in items})
    log(f"[ITEMS] {len(items)} scoreable; per task {{t: n}}: " + str({t: sum(i.eval_slug == t for i in items) for t in tasks}))
    runner0 = ReadoutEvalRunner(model, {}, layers=[args.layer], max_seq_len=512)
    residuals = runner0.record_residuals(items, cache_path=str(out_dir / "residuals_cache.pt"), hf_model_name=args.model_id)
    logit = S3.logit_lens(model, args)
    cc = CondenseConfig(pass_k=10, top_n=3, steps=args.steps)
    names = pick_names(args)
    if args.name_prefixes:
        pf = tuple(x for x in args.name_prefixes.split(",") if x)
        names = [n for n in names if n.startswith(pf)]
    shard_i, shard_n = 0, 1
    if args.shard == "auto":
        shard_i, shard_n = int(os.environ.get("SLURM_PROCID", "0")), int(os.environ.get("SLURM_NTASKS", "1"))
    elif args.shard:
        shard_i, shard_n = (int(x) for x in args.shard.split("/"))
    if args.claims:        # stable list (does not shrink when other workers delete finished experts); work is claimed per name
        pf = tuple(x for x in args.name_prefixes.split(",") if x) or ("",)
        names = sorted(p.name for p in Path(args.stage2_dir).iterdir()
                       if p.is_dir() and p.name.startswith(pf) and (p / "labels.npy").exists() and p.name not in ("baseline", "common"))
        log(f"[CLAIMS] {len(names)} candidate partitions; claim dir {args.claims}")
    if args.claims:
        shard_i, shard_n = 0, 1                          # dynamic: every worker walks the whole list and claims what is free
    claimed = []
    all_names = list(names)
    names = names[shard_i::shard_n]
    log(f"[SHARD] {shard_i}/{shard_n}: {len(names)} of {len(all_names)} partitions")
    root2 = Path(args.stage2_dir)
    missing = sorted(p.name for p in root2.iterdir() if p.is_dir() and p.name not in ("baseline", "common")
                     and (p / "labels.npy").exists() and not (p / "expert_jacobians_fp32.npy").exists()
                     and not (out_dir / "split" / p.name).exists())
    if missing and args.names == "auto" and not args.allow_missing and not args.name_prefixes:
        raise RuntimeError(f"{len(missing)} partitions have labels but no experts and no results yet (e.g. {missing[:3]}): "
                           f"stage2b_controls.py has not finished (or was interrupted). Rerun it, or pass --allow-missing.")
    protocols = ["split", "loto"] if args.protocol == "both" else [args.protocol]
    seeds = [int(x) for x in args.seeds.split(",")]

    def units(protocol):
        if protocol == "split":
            out = []
            for s in seeds:
                fit, held = split_fitting_items(items, seed=s, fit_fraction=args.fit_fraction)
                out.append((f"seed{s}", fit, held))
            return out
        out = []
        for a in tasks:
            rest = [i for i in items if i.eval_slug != a]
            rng = np.random.default_rng(1000 + tasks.index(a))
            if len(rest) > args.loto_max_fit:
                rest = [rest[j] for j in sorted(rng.choice(len(rest), args.loto_max_fit, replace=False))]
            out.append((f"task_{a}", rest, [i for i in items if i.eval_slug == a]))
        return out

    cfg = S3.make_config(args, d, 8, args.n_prompts)
    for protocol in protocols:
        U = units(protocol)
        pnames = names if protocol == "split" else loto_names(names, args.loto_rand_draws)
        if protocol == "loto" and args.loto_prefixes:       # leave-one-task-out only for these partitions (saves GPU time)
            lp = tuple(x for x in args.loto_prefixes.split(",") if x)
            pnames = [n for n in pnames if n.startswith(lp)]
        pdir = out_dir / protocol
        # reference lenses
        ref_ej = None
        for unit, fit, held in U:
            f = pdir / "_reference" / f"{unit}_ranks.csv"
            if f.exists() and not args.force:
                continue
            if ref_ej is None:
                nm0 = pnames[0]
                ref_ej = S3.build_expert_jacobians(torch.from_numpy(np.load(Path(args.stage2_dir) / nm0 / "expert_jacobians_fp32.npy")),
                                                   json.loads((Path(args.stage2_dir) / nm0 / "report.json").read_text())["experts"]["cluster_counts"],
                                                   base_post, g, args.layer, cfg)
            base = ref_ej.pooled_lens(checkpoint_name="baseline_global")
            ranks = ReadoutEvalRunner(model, {"logit": logit, "baseline_global": base}, layers=[args.layer],
                                      max_seq_len=512, excluded_token_ids=excluded).run(held)
            f.parent.mkdir(parents=True, exist_ok=True); ranks.to_csv(f, index=False)
            (pdir / "_reference" / f"{unit}_split.json").write_text(json.dumps(
                {"fit": [[i.eval_slug, i.name] for i in fit], "held_out": [[i.eval_slug, i.name] for i in held]}))
        del ref_ej
        for ni, name in enumerate(pnames):
            todo = [(u, fit, held) for (u, fit, held) in U if args.force or not (pdir / name / f"{u}_ranks.csv").exists()]
            if not todo:
                continue
            if args.claims:
                try:
                    os.makedirs(Path(args.claims) / f"{protocol}__{name}")
                except FileExistsError:
                    continue
                claimed.append(name)
                if not (Path(args.stage2_dir) / name / "expert_jacobians_fp32.npy").exists():
                    log(f"[WARN] {name}: no experts on disk and no results; skipped (run stage2c_seeds.py experts)")
                    continue
            t0 = time.time()
            ex = torch.from_numpy(np.load(Path(args.stage2_dir) / name / "expert_jacobians_fp32.npy"))
            cnt = json.loads((Path(args.stage2_dir) / name / "report.json").read_text())["experts"]["cluster_counts"]
            ej = S3.build_expert_jacobians(ex, cnt, base_post, g, args.layer, cfg)
            del ex
            for unit, fit, held in todo:
                lens, info = fit_lens(model, args, ej, residuals, excluded, fit, name, cc)
                ranks = ReadoutEvalRunner(model, {name: lens}, layers=[args.layer], max_seq_len=512,
                                          excluded_token_ids=excluded).run(held)
                (pdir / name).mkdir(parents=True, exist_ok=True)
                ranks.to_csv(pdir / name / f"{unit}_ranks.csv", index=False)
                (pdir / name / f"{unit}_weights.json").write_text(json.dumps(info))
                del lens
            log(f"[{protocol}] {ni + 1}/{len(pnames)} {name}: {len(todo)} units in {time.time() - t0:.0f}s "
                f"(last fit recall@10 {info['train_macro_recall_at_10']:.3f})")
            del ej
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    cp = tuple(x for x in (args.cleanup_prefixes.split(",") if args.cleanup_prefixes else []) if x)
    if args.cleanup_random:
        cp += ("rand_",)
    if cp:                                               # only after every protocol is finished
        for n in (claimed if args.claims else names):
            if n.startswith(cp):
                (Path(args.stage2_dir) / n / "expert_jacobians_fp32.npy").unlink(missing_ok=True)
    (out_dir / "done_controls").write_text(time.strftime("%F %T"))
    log("[DONE]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-dir", required=True)
    ap.add_argument("--stage2-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--share-dir", default=None, help="Stage-3 out dir: reuse its model_correctness.csv and residuals_cache.pt")
    ap.add_argument("--model-id", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--hf-home", default=None)
    ap.add_argument("--layer", type=int, default=20)
    ap.add_argument("--names", default="auto", help="comma list of partition dirs, or auto (every dir with experts)")
    ap.add_argument("--protocol", choices=["split", "loto", "both"], default="both")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--fit-fraction", type=float, default=0.2)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--loto-max-fit", type=int, default=120)
    ap.add_argument("--loto-rand-draws", type=int, default=5, help="random draws per metric included in the LOTO protocol")
    ap.add_argument("--loto-prefixes", default="", help="run the LOTO protocol only for partitions whose name starts with one of these (comma list)")
    ap.add_argument("--n-prompts", type=int, default=100)
    ap.add_argument("--cleanup-random", action="store_true", help="delete random-partition experts after scoring (saves disk)")
    ap.add_argument("--name-prefixes", default="", help="score only partitions whose name starts with one of these (comma list)")
    ap.add_argument("--shard", default="", help="'auto' (SLURM_PROCID/SLURM_NTASKS) or 'i/n': this process scores names[i::n]")
    ap.add_argument("--claims", default="", help="directory for per-partition claim markers: workers pull partitions dynamically (use with --shard auto)")
    ap.add_argument("--cleanup-prefixes", default="", help="delete the experts of finished partitions with these name prefixes")
    ap.add_argument("--allow-missing", action="store_true", help="score only the partitions whose experts exist")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.hf_home:
        os.environ["HF_HOME"] = args.hf_home
    S3.add_repo(args.repo_dir)
    torch.backends.cuda.matmul.allow_tf32 = False
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    import jlens
    t0 = time.time()
    hf = AutoModelForImageTextToText.from_pretrained(args.model_id, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    model = jlens.from_hf(hf, AutoTokenizer.from_pretrained(args.model_id))
    log(f"[MODEL] loaded in {time.time() - t0:.0f}s")
    run(model, args, Path(args.out_dir).resolve())


if __name__ == "__main__":
    main()
