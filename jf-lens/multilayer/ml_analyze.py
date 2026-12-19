#!/usr/bin/env python
"""Tables and figures for the multi-layer run.

layer_tables(result_dir, layer)   per layer, called by run_layers.py right after scoring (small permanent CSVs)
aggregate(run_dir, layers)        all layers -> run_dir/results/*.csv and run_dir/figures/*.png

Metric (same convention as the earlier notebooks): rows with rank > 0, hit = rank <= 10, item score = mean hit over the
item's intermediates, per-eval recall@10 = mean over held-out items of that eval, macro = mean over the five evals.
Method averages: mean over the 5 clustering seeds and the 5 split seeds. Band = sd over the clustering seeds
(for global average / logit lens, which have no clustering, sd over the 5 splits).

    python ml_analyze.py <run_dir>          # rebuild everything from results/L*/
"""
import json, re, sys
from pathlib import Path

import numpy as np
import pandas as pd

K_HIT = 10
EVALS = ["association", "multihop", "multilingual", "poetry", "typo"]
METHOD_OF = {"bhatt": "bhattacharyya", "euclid": "euclid", "fisher": "fisher", "jpp": "jpp",
             "kmx": "kmeans_raw", "rand": "random"}
MAIN = ["global_avg", "bhattacharyya", "euclid", "fisher", "jpp"]
ORDER = ["logit", "global_avg", "bhattacharyya", "euclid", "fisher", "jpp", "kmeans_raw", "random"]
LABEL = {"logit": "logit lens", "global_avg": "global average", "bhattacharyya": "Bhattacharyya", "euclid": "Euclid",
         "fisher": "Fisher", "jpp": "J++ (k-means)", "kmeans_raw": "k-means, raw acts", "random": "random partition"}
# Categorical slots 1-4 of the validated default palette (adjacent CVD dE >= 11.8); neutrals for the references.
COLOR = {"bhattacharyya": "#257de0", "euclid": "#f47230", "fisher": "#00b894", "jpp": "#f2a600",
         "global_avg": "#191919", "logit": "#9c9c9c", "kmeans_raw": "#f2a600", "random": "#9c9c9c"}
STYLE = {"bhattacharyya": ("-", "o"), "euclid": ("-", "s"), "fisher": ("-", "D"), "jpp": ("-", "^"),
         "global_avg": ("-", "x"), "logit": ("--", None), "kmeans_raw": (":", "v"), "random": (":", None)}
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"


def split_name(lens):
    if lens == "baseline_global":
        return "global_avg", -1
    if lens == "logit":
        return "logit", -1
    m = re.match(r"^([a-z]+)_s(\d+)$", lens)
    if m and m.group(1) in METHOD_OF:
        return METHOD_OF[m.group(1)], int(m.group(2))
    return lens, -1


# ------------------------------------------------------------------------------------------------ per layer
def read_ranks(score_dir):
    rows = []
    for proto in ("split", "loto"):
        for f in sorted((Path(score_dir) / proto).glob("*/*_ranks.csv")):
            d = pd.read_csv(f)
            d = d[d["rank"] > 0]
            d["protocol"] = proto
            d["unit"] = f.name[:-len("_ranks.csv")]
            rows.append(d[["protocol", "unit", "lens", "eval", "item", "intermediate", "rank"]])
    if not rows:
        raise FileNotFoundError(f"no *_ranks.csv under {score_dir}")
    R = pd.concat(rows, ignore_index=True)
    R["hit"] = (R["rank"] <= K_HIT).astype(float)
    return R


def layer_tables(rdir, layer):
    rdir = Path(rdir)
    R = read_ranks(rdir / "score")
    IS = R.groupby(["protocol", "lens", "unit", "eval", "item"])["hit"].mean().rename("item_hit").reset_index()
    long = IS.groupby(["protocol", "lens", "unit", "eval"])["item_hit"].agg(recall10="mean", n_items="size").reset_index()
    ms = long["lens"].map(split_name)
    long.insert(0, "layer", layer)
    long["method"] = [m for m, _ in ms]
    long["cseed"] = [s for _, s in ms]
    long.to_csv(rdir / "recall10_long.csv", index=False)
    IS[IS["protocol"] == "split"].assign(layer=layer).to_csv(rdir / "item_hits_split.csv.gz", index=False)
    mac = long.groupby(["protocol", "method", "cseed", "unit"])["recall10"].mean().groupby(["protocol", "method", "cseed"]).mean()
    summ = {"layer": layer, "macro_recall10_split": {}}
    s = mac.xs("split", level="protocol") if "split" in mac.index.get_level_values(0) else mac.iloc[:0]
    for m, g in s.groupby(level="method"):
        summ["macro_recall10_split"][m] = {"mean": float(g.mean()), "n_cluster_seeds": int(len(g))}
    tw = rdir / "twonn_summary.json"
    if tw.exists():
        t = json.loads(tw.read_text())
        summ["twonn"] = {k: t[k] for k in ("d_mle", "ci95", "n_valid") if k in t}
    (rdir / "layer_summary.json").write_text(json.dumps(summ, indent=1))
    return long


# ------------------------------------------------------------------------------------------------ aggregation
def macro_table(long, protocol="split"):
    """-> DataFrame [layer, method, cseed, macro] (mean over units; macro over evals) and per-eval table."""
    d = long[long["protocol"] == protocol]
    pe = d.groupby(["layer", "method", "cseed", "eval"])["recall10"].mean().reset_index()      # mean over units
    ma = pe.groupby(["layer", "method", "cseed"])["recall10"].mean().rename("macro").reset_index()
    return ma, pe


def band(ma, long):
    """mean and sd per (layer, method); sd over clustering seeds, or over splits for methods without clustering."""
    out = []
    for (L, m), g in ma.groupby(["layer", "method"]):
        if len(g) > 1:
            out.append((L, m, g["macro"].mean(), g["macro"].std(ddof=1), len(g), "cluster seeds"))
        else:
            u = long[(long["protocol"] == "split") & (long["layer"] == L) & (long["method"] == m)]
            v = u.groupby(["unit", "eval"])["recall10"].mean().groupby("unit").mean()
            out.append((L, m, g["macro"].mean(), v.std(ddof=1) if len(v) > 1 else np.nan, len(v), "splits"))
    return pd.DataFrame(out, columns=["layer", "method", "mean", "sd", "n", "sd_over"])


def paired_vs_global(run_dir, layers, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for L in layers:
        f = Path(run_dir) / "results" / f"L{L:02d}" / "item_hits_split.csv.gz"
        if not f.exists():
            continue
        d = pd.read_csv(f)
        d["method"] = [split_name(l)[0] for l in d["lens"]]
        h = d.groupby(["method", "eval", "item"])["item_hit"].mean().unstack("method")      # mean over units and clustering seeds
        if "global_avg" not in h.columns:
            continue
        for m in h.columns:
            if m in ("global_avg",):
                continue
            diffs = {e: (h.loc[e][m] - h.loc[e]["global_avg"]).dropna().values for e in EVALS if e in h.index.get_level_values(0)}
            diffs = {e: v for e, v in diffs.items() if len(v)}
            if not diffs:
                continue
            point = float(np.mean([v.mean() for v in diffs.values()]))
            bs = np.mean([[rng.choice(v, len(v)).mean() for _ in range(B)] for v in diffs.values()], axis=0)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            rows.append({"layer": L, "method": m, "diff_vs_global": point, "ci_lo": float(lo), "ci_hi": float(hi),
                         "n_items": int(sum(len(v) for v in diffs.values()))})
    return pd.DataFrame(rows)


def aggregate(run_dir, layers=None):
    run_dir = Path(run_dir)
    files = sorted((run_dir / "results").glob("L*/recall10_long.csv"))
    if not files:
        print("no per-layer tables yet")
        return
    long = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if layers:
        long = long[long["layer"].isin(layers)]
    res = run_dir / "results"
    long.to_csv(res / "all_layers_recall10_long.csv", index=False)
    ma, pe = macro_table(long)
    bd = band(ma, long)
    bd.to_csv(res / "macro_recall10_by_layer_method.csv", index=False)
    pe.groupby(["layer", "method", "eval"])["recall10"].agg(["mean", "std", "count"]).reset_index().to_csv(
        res / "per_eval_recall10_by_layer_method.csv", index=False)
    ma.to_csv(res / "macro_recall10_per_cluster_seed.csv", index=False)
    lays = sorted(long["layer"].unique())
    pv = paired_vs_global(run_dir, lays)
    pv.to_csv(res / "paired_diff_vs_global_average.csv", index=False)
    summary_by_method(bd, res)
    meta = collect_meta(run_dir, lays)
    fig = run_dir / "figures"
    fig.mkdir(exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    figs = [f_macro(bd, fig), f_per_eval(pe, fig), f_gain(pv, fig), f_heat(bd, fig), f_controls(bd, fig),
            f_loto(long, fig), f_structure(meta, fig)]
    write_report(run_dir, bd, pv, meta, [f for f in figs if f])
    print(f"wrote tables to {res} and {len([f for f in figs if f])} figures to {fig}")


def summary_by_method(bd, res):
    p = bd.pivot(index="layer", columns="method", values="mean")
    main = [m for m in MAIN if m in p.columns]
    rk = p[main].rank(axis=1, ascending=False)
    out = pd.DataFrame({"mean_macro_over_layers": p[main].mean(), "mean_rank": rk.mean(),
                        "layers_best": (rk == 1).sum(),
                        "layers_above_global": (p[main].sub(p["global_avg"], axis=0) > 0).sum() if "global_avg" in p else np.nan})
    out.to_csv(res / "summary_by_method.csv")


def collect_meta(run_dir, layers):
    rows = []
    for L in layers:
        d = Path(run_dir) / "results" / f"L{L:02d}"
        r = {"layer": L}
        f = d / "partitions" / "partition_diagnostics.json"
        if f.exists():
            g = json.loads(f.read_text())
            for pre, v in g.get("ari_between_seeds", {}).items():
                r[f"seed_ari_{pre}"] = v["mean"]
            a = g.get("ari_between_methods_seed0", {})
            for k in ("bhatt", "euclid", "fisher", "kmx"):
                if f"{k}_s0" in a and "jpp_s0" in a.get(f"{k}_s0", {}):
                    r[f"ari_{k}_vs_jpp"] = a[f"{k}_s0"]["jpp_s0"]
            for x, y in (("bhatt", "fisher"), ("euclid", "fisher"), ("bhatt", "euclid")):
                if f"{x}_s0" in a and f"{y}_s0" in a.get(f"{x}_s0", {}):
                    r[f"ari_{x}_vs_{y}"] = a[f"{x}_s0"][f"{y}_s0"]
        t = d / "twonn_summary.json"
        if t.exists():
            j = json.loads(t.read_text())
            if isinstance(j.get("d_mle"), (int, float)):
                r["d_mle"] = j["d_mle"]
        rows.append(r)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ figures
def style():
    import matplotlib as mpl
    mpl.rcParams.update({"figure.dpi": 110, "savefig.dpi": 160, "font.size": 9.5, "axes.edgecolor": "#b0b0b0",
                         "axes.labelcolor": TXT2, "xtick.color": TXT2, "ytick.color": TXT2, "text.color": TXT,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                         "grid.linewidth": 0.7, "axes.axisbelow": True, "legend.frameon": False,
                         "axes.titleweight": "regular", "axes.titlesize": 10.5, "axes.titlecolor": TXT})


def line(ax, x, y, m, sd=None, label=True):
    ls, mk = STYLE[m]
    ax.plot(x, y, ls=ls, marker=mk, ms=5, lw=2 if m != "random" else 1.5, color=COLOR[m], label=LABEL[m] if label else None,
            markeredgecolor="white", markeredgewidth=0.6 if mk and mk != "x" else 0, zorder=3)
    if sd is not None and np.isfinite(np.asarray(sd)).any():
        sd = np.nan_to_num(np.asarray(sd, float))
        ax.fill_between(x, np.asarray(y) - sd, np.asarray(y) + sd, color=COLOR[m], alpha=0.13, lw=0, zorder=2)


def legend_below(ax, ncol):
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=ncol, fontsize=8.5, handlelength=2.6)


def f_macro(bd, fig):
    style()
    import matplotlib.pyplot as plt
    f, ax = plt.subplots(figsize=(8.6, 5.0))
    for m in ["logit"] + MAIN:
        g = bd[bd["method"] == m].sort_values("layer")
        if g.empty:
            continue
        line(ax, g["layer"], g["mean"], m, g["sd"])
    lays = sorted(bd["layer"].unique())
    ax.set_xticks(lays); ax.set_xlim(lays[0] - 1, lays[-1] + 1)
    ax.set_xlabel("source layer"); ax.set_ylabel("macro recall@10 (held-out items)")
    ax.set_title("Macro recall@10 by layer (band: sd over clustering seeds; global average / logit: sd over splits)", loc="left")
    legend_below(ax, 6)
    p = fig / "fig1_macro_recall10_vs_layer.png"; f.tight_layout(); f.savefig(p); plt.close(f)
    return p


def f_per_eval(pe, fig):
    style()
    import matplotlib.pyplot as plt
    evs = [e for e in EVALS if e in set(pe["eval"])]
    f, axs = plt.subplots(2, 3, figsize=(12, 6.2), sharex=True)
    for ax, e in zip(axs.ravel(), evs):
        for m in ["logit"] + MAIN:
            g = pe[(pe["method"] == m) & (pe["eval"] == e)].groupby("layer")["recall10"]
            if g.ngroups == 0:
                continue
            mu, sd = g.mean(), g.std(ddof=1)
            line(ax, mu.index.values, mu.values, m, sd.values if m not in ("global_avg", "logit") else None, label=(e == evs[0]))
        ax.set_title(e, loc="left"); ax.set_xlabel("source layer"); ax.set_ylabel("recall@10")
        ax.set_xticks(sorted(pe["layer"].unique()))
    for ax in axs.ravel()[len(evs):]:
        ax.axis("off")
    h, l = axs.ravel()[0].get_legend_handles_labels()
    axs.ravel()[-1].legend(h, l, loc="center", fontsize=9)
    f.suptitle("Recall@10 per evaluation file (mean over clustering seeds and splits)", x=0.01, ha="left", fontsize=11)
    p = fig / "fig2_per_eval_vs_layer.png"; f.tight_layout(); f.savefig(p); plt.close(f)
    return p


def f_gain(pv, fig):
    if pv.empty:
        return None
    style()
    import matplotlib.pyplot as plt
    f, ax = plt.subplots(figsize=(8.6, 4.4))
    ms = [m for m in ["bhattacharyya", "euclid", "fisher", "jpp"] if m in set(pv["method"])]
    lays = sorted(pv["layer"].unique())
    off = np.linspace(-0.6, 0.6, len(ms))
    for o, m in zip(off, ms):
        g = pv[pv["method"] == m].sort_values("layer")
        x = g["layer"].values + o
        ax.errorbar(x, g["diff_vs_global"], yerr=[g["diff_vs_global"] - g["ci_lo"], g["ci_hi"] - g["diff_vs_global"]],
                    fmt=STYLE[m][1] or "o", ms=5, color=COLOR[m], ecolor=COLOR[m], elinewidth=1.3, capsize=0, label=LABEL[m],
                    markeredgecolor="white", markeredgewidth=0.6)
    ax.axhline(0, color=TXT, lw=1)
    ax.set_xticks(lays); ax.set_xlabel("source layer"); ax.set_ylabel("macro recall@10 minus global average")
    ax.set_title("Paired gain over the global-average Jacobian (95% bootstrap CI over held-out items)", loc="left")
    legend_below(ax, 4)
    p = fig / "fig3_gain_over_global_average.png"; f.tight_layout(); f.savefig(p); plt.close(f)
    return p


def f_heat(bd, fig):
    style()
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    p = bd.pivot(index="method", columns="layer", values="mean")
    rows = [m for m in ["bhattacharyya", "euclid", "fisher", "jpp"] if m in p.index]
    if "global_avg" not in p.index or not rows:
        return None
    D = p.loc[rows].sub(p.loc["global_avg"], axis=1)
    cm = LinearSegmentedColormap.from_list("div", ["#ec4647", "#efefef", "#257de0"])
    v = max(abs(np.nanmin(D.values)), abs(np.nanmax(D.values)), 1e-3)
    f, ax = plt.subplots(figsize=(max(7, 0.62 * D.shape[1] + 2.5), 2.8))
    ax.grid(False)
    im = ax.imshow(D.values, cmap=cm, vmin=-v, vmax=v, aspect="auto")
    ax.set_xticks(range(D.shape[1])); ax.set_xticklabels(D.columns)
    ax.set_yticks(range(D.shape[0])); ax.set_yticklabels([LABEL[m] for m in D.index])
    for i in range(D.shape[0]):
        for j in range(D.shape[1]):
            val = D.values[i, j]
            if np.isfinite(val):
                ax.text(j, i, f"{val:+.3f}", ha="center", va="center", fontsize=7.5, color=TXT)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("source layer"); ax.set_title("Macro recall@10 minus global average (blue: better, red: worse)", loc="left")
    f.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    pth = fig / "fig4_heatmap_gain_by_method_layer.png"; f.tight_layout(); f.savefig(pth); plt.close(f)
    return pth


def f_controls(bd, fig):
    have = set(bd["method"])
    if not ({"random", "kmeans_raw"} & have):
        return None
    style()
    import matplotlib.pyplot as plt
    f, ax = plt.subplots(figsize=(8.6, 5.0))
    for m in ["global_avg", "random", "kmeans_raw", "jpp", "fisher"]:
        g = bd[bd["method"] == m].sort_values("layer")
        if not g.empty:
            line(ax, g["layer"], g["mean"], m, g["sd"])
    lays = sorted(bd["layer"].unique())
    ax.set_xticks(lays); ax.set_xlim(lays[0] - 1, lays[-1] + 1)
    ax.set_xlabel("source layer"); ax.set_ylabel("macro recall@10")
    ax.set_title("Controls: random partition (null) and k-means on raw activations (J++ without unit-norm / PCA)", loc="left")
    legend_below(ax, 5)
    p = fig / "fig5_null_and_ablation.png"; f.tight_layout(); f.savefig(p); plt.close(f)
    return p


def f_loto(long, fig):
    d = long[(long["protocol"] == "loto") & (long["cseed"].isin([-1, 0]))]
    if d.empty:
        return None
    style()
    import matplotlib.pyplot as plt
    pe = d.groupby(["layer", "method", "eval"])["recall10"].mean().groupby(["layer", "method"]).mean().reset_index()
    lays = sorted(pe["layer"].unique())
    ms = [m for m in ["global_avg", "bhattacharyya", "euclid", "fisher", "jpp", "kmeans_raw", "random"] if m in set(pe["method"])]
    f, ax = plt.subplots(figsize=(max(7, 1.6 * len(lays) + 3), 4.2))
    w = 0.8 / len(ms)
    for i, m in enumerate(ms):
        g = pe[pe["method"] == m].set_index("layer").reindex(lays)
        ax.bar(np.arange(len(lays)) + (i - (len(ms) - 1) / 2) * w, g["recall10"].values, width=w * 0.86,
               color=COLOR[m], label=LABEL[m], hatch="//" if m in ("random", "kmeans_raw") else None,
               edgecolor="white", linewidth=0.6)
    ax.set_xticks(range(len(lays))); ax.set_xticklabels([f"layer {l}" for l in lays])
    ax.set_ylabel("macro recall@10 on the held-out task")
    ax.set_title("Leave-one-task-out: weights fitted on four tasks, scored on the fifth (clustering seed 0)", loc="left")
    ax.legend(ncol=4, fontsize=8, loc="upper left")
    p = fig / "fig6_leave_one_task_out.png"; f.tight_layout(); f.savefig(p); plt.close(f)
    return p


def f_structure(meta, fig):
    if meta.empty or meta.shape[1] <= 1:
        return None
    style()
    import matplotlib.pyplot as plt
    f, axs = plt.subplots(1, 3, figsize=(13, 3.9))
    ax = axs[0]
    for pre, m in (("bhatt", "bhattacharyya"), ("euclid", "euclid"), ("fisher", "fisher"), ("jpp", "jpp")):
        c = f"seed_ari_{pre}"
        if c in meta:
            line(ax, meta["layer"], meta[c], m)
    ax.set_title("Stability: mean ARI between clustering seeds", loc="left", fontsize=9.5); ax.set_xlabel("source layer"); ax.set_ylabel("ARI")
    ax.legend(fontsize=8)
    ax = axs[1]
    for pre, m in (("bhatt", "bhattacharyya"), ("euclid", "euclid"), ("fisher", "fisher")):
        c = f"ari_{pre}_vs_jpp"
        if c in meta:
            line(ax, meta["layer"], meta[c], m)
    ax.set_title("Agreement with the J++ partition (ARI, seed 0)", loc="left", fontsize=9.5); ax.set_xlabel("source layer"); ax.set_ylabel("ARI")
    ax.legend(fontsize=8)
    ax = axs[2]
    if "d_mle" in meta:
        ax.plot(meta["layer"], meta["d_mle"], "-o", color=TXT, lw=2, ms=5, markeredgecolor="white")
    ax.set_title("TwoNN intrinsic dimension of the activations", loc="left", fontsize=9.5); ax.set_xlabel("source layer"); ax.set_ylabel("d (MLE)")
    for ax in axs:
        ax.set_xticks(list(meta["layer"]))
    p = fig / "fig7_partition_structure.png"; f.tight_layout(); f.savefig(p); plt.close(f)
    return p


def write_report(run_dir, bd, pv, meta, figs):
    p = bd.pivot(index="layer", columns="method", values="mean")
    cols = [c for c in ORDER if c in p.columns]
    t = p[cols].round(3)
    lines = ["# Multi-layer JF-lens results (auto-generated)\n",
             "Macro recall@10 (mean over the five evaluation files; mean over clustering seeds and the 5 split seeds).\n",
             "| layer | " + " | ".join(LABEL[c] for c in cols) + " | best of the five |", "|" + "---|" * (len(cols) + 2)]
    for L, r in t.iterrows():
        best = max((m for m in MAIN if m in r.index), key=lambda m: r[m])
        lines.append(f"| {L} | " + " | ".join(f"{r[c]:.3f}" for c in cols) + f" | {LABEL[best]} |")
    sm = Path(run_dir) / "results" / "summary_by_method.csv"
    if sm.exists():
        d = pd.read_csv(sm).round(3)
        try:
            tab = d.to_markdown(index=False)
        except Exception:                                  # tabulate not installed
            tab = "```\n" + d.to_string(index=False) + "\n```"
        lines += ["\n## Summary over layers\n", tab]
    lines += ["\n## Figures\n"] + [f"- figures/{f.name}" for f in figs]
    (Path(run_dir) / "REPORT.md").write_text("\n".join(lines))


if __name__ == "__main__":
    rd = Path(sys.argv[1])
    aggregate(rd)
