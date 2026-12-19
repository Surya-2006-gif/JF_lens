#!/usr/bin/env python
"""CPU self-test of the multi-layer machinery with tiny synthetic data and stub GPU workers (no model, no Slurm).

It checks: the per-layer state machine, resume after a crash in the middle of R-LRP, the real Stage-2 `prep` and
`ml_partitions.py` on synthetic Jacobians, the scoring hand-off, per-layer cleanup and the aggregation / figures.

    python selftest.py            # ~1-2 min on a laptop CPU
"""
import json, os, shutil, subprocess, sys, tempfile, textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                      # folder with the real stage2_worker.py / stage2b_controls.py

STUBDATA = '''
import numpy as np, torch
D, M, V, T, KL = 16, 3, 40, 128, 8
def latent(layer, p):
    rng = np.random.default_rng(1000 * layer + p)
    z = rng.integers(0, KL, size=T)
    cen = np.random.default_rng(7 + layer).normal(size=(KL, D)) * 3.0
    X = cen[z] + rng.normal(size=(T, D)) * 0.8
    return z, X.astype(np.float32)
def jac(layer, z):
    r = np.random.default_rng(99 + layer)
    base = r.normal(size=(D, D)) * 0.1
    per = r.normal(size=(KL, D, D)) * 0.05
    return np.stack([base + per[k] for k in z]).astype(np.float16)
def probs(layer, z):
    r = np.random.default_rng(5 + layer)
    lg = r.normal(size=(KL, V)) * 2.0
    e = np.exp(lg[z]); return (e / e.sum(1, keepdims=True)).astype(np.float32)
'''

GEOMETRY = '''
import argparse, json, os, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).parent))
from stubdata import *
ap = argparse.ArgumentParser()
for k in ("--mode", "--model-id", "--hf-home", "--data-dir", "--output-dir", "--tokens", "--skip-tokens", "--batch-size",
          "--twonn-sample-size", "--k", "--center"):
    ap.add_argument(k)
ap.add_argument("--layer", type=int); ap.add_argument("--world-size", type=int)
ap.add_argument("--rank", type=int, default=int(os.environ.get("SLURM_PROCID", "0")))
a = ap.parse_args()
out = Path(a.output_dir); P = len(json.loads((Path(a.data_dir) / "query.json").read_text())["prompts"])
(out / "activations").mkdir(parents=True, exist_ok=True)
L = a.layer
if a.mode == "extract":
    (out / "shards").mkdir(exist_ok=True); (out / "shards" / f"r{a.rank}").write_text("x")
elif a.mode == "merge":
    X = np.concatenate([latent(L, p)[1] for p in range(P)]).astype(np.float16)
    mm = np.memmap(out / "activations" / f"query_layer{L}.f16.mmap", mode="w+", dtype=np.float16, shape=X.shape); mm[:] = X; mm.flush()
    (out / "activations" / f"reference_layer{L}.f16.mmap").write_bytes(b"0" * 1000)
    (out / "activations" / "activation_meta.json").write_text(json.dumps({"layer_idx": L, "tokens_per_prompt": T, "query_shape": [P * T, D]}))
elif a.mode == "twonn":
    (out / "twonn").mkdir(exist_ok=True); (out / "twonn" / f"part{a.rank}").write_text("x")
elif a.mode == "twonn-agg":
    (out / "twonn").mkdir(exist_ok=True)
    (out / "twonn" / "twonn_summary.json").write_text(json.dumps({"d_mle": 3.0 + L / 10, "ci95": [2.8, 3.4], "n_valid": 100, "n_prompts_in_sample": 6}))
elif a.mode == "tangent":
    (out / "tangent_bases").mkdir(exist_ok=True)
    for p in range(a.rank, P, a.world_size):
        z, X = latent(L, p)
        Q = torch.linalg.qr(torch.randn(D, M, generator=torch.Generator().manual_seed(p)))[0]
        torch.save({"basis": Q[None].repeat(T, 1, 1).half(), "tangent_dim": M, "k_neighbors": 200}, out / "tangent_bases" / f"prompt_{p:04d}_layer{L}.pt")
print("geometry stub", a.mode, "ok")
'''

RLRP = '''
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).parent))
from stubdata import *
ap = argparse.ArgumentParser()
for k in ("--model-id", "--hf-home", "--prompt-file", "--q-mode", "--q-dir", "--what", "--prob-cache-dtype"):
    ap.add_argument(k)
for k in ("--first-prompt", "--n-prompts", "--source-layer", "--skip-first-source", "--jvp-lanes", "--vocab-chunk"):
    ap.add_argument(k, type=int)
ap.add_argument("--output-dir"); ap.add_argument("--cache-probs", action="store_true")
a = ap.parse_args()
rank = int(os.environ.get("SLURM_PROCID", "0")); world = int(os.environ.get("SLURM_NTASKS", "1"))
fail_after = int(os.environ.get("STUB_FAIL_AFTER", "0")); L = a.source_layer; done_n = 0
out = Path(a.output_dir) / f"node_{rank}"; out.mkdir(parents=True, exist_ok=True)
for p in range(a.first_prompt, a.first_prompt + a.n_prompts):
    if p % world != rank: continue
    if (out / f"prompt_{p:04d}_metadata.json").exists(): continue
    if fail_after and done_n >= fail_after:
        print("stub crash"); sys.exit(1)
    z, X = latent(L, p)
    J = jac(L, z).copy(); J[0] = 0
    np.save(out / f"prompt_{p:04d}_Jbar_by_source.npy", J)
    np.save(out / f"prompt_{p:04d}_probabilities.npy", probs(L, z))
    G = torch.stack([torch.eye(M) * (1 + 0.1 * int(k)) for k in z]).float()
    torch.save({"G_by_source": G}, out / f"prompt_{p:04d}_Fisher_by_source.pt")
    (out / f"prompt_{p:04d}_metadata.json").write_text(json.dumps({"prompt_index": p, "seq_len": 128,
        "gates": {"duality": {"rel_err": 1e-6}}, "fisher_min_eig_ratio": 0.1}))
    done_n += 1
print("rlrp stub finished", done_n)
'''

CONTROLS = '''
import argparse, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
ap = argparse.ArgumentParser()
for k in ("--repo-dir", "--stage2-dir", "--out-dir", "--model-id", "--hf-home", "--protocol", "--seeds", "--claims", "--shard",
          "--loto-prefixes", "--name-prefixes"):
    ap.add_argument(k, default="")
ap.add_argument("--layer", type=int); ap.add_argument("--n-prompts", type=int); ap.add_argument("--loto-rand-draws", type=int)
ap.add_argument("--allow-missing", action="store_true")
a = ap.parse_args()
out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True); s2 = Path(a.stage2_dir)
EV = ["association", "multihop", "multilingual", "poetry", "typo"]
Q = {"logit": .07, "baseline_global": .20, "bhatt": .21, "euclid": .26, "fisher": .34, "jpp": .30, "kmx": .28, "rand": .20}
(out / "model_correctness.csv").write_text("item,correct\\n1,1\\n")
if not (out / "residuals_cache.pt").exists(): torch.save({"x": 1}, out / "residuals_cache.pt")
def ranks(lens, held_seed, evs):
    rng = np.random.default_rng(abs(hash((lens, held_seed, a.layer))) % 2**32)
    pre = lens.split("_s")[0]; q = Q.get(pre, Q.get(lens, .2)) * (1 + a.layer / 60) + rng.normal() * .01
    rows = []
    for e in evs:
        for i in range(25):
            for j in range(3):
                rows.append({"eval": e, "lens": lens, "item": f"{e}{i}", "intermediate": f"w{j}", "layer": a.layer,
                             "rank": 5 if rng.random() < q else int(rng.integers(50, 5000)), "n_candidates": 1})
    return pd.DataFrame(rows)
seeds = [int(x) for x in a.seeds.split(",")]
protos = ["split", "loto"] if a.protocol == "both" else [a.protocol]
names = sorted(p.name for p in s2.iterdir() if p.is_dir() and (p / "labels.npy").exists() and p.name.startswith(tuple(a.name_prefixes.split(",")) if a.name_prefixes else ("",)))
lp = tuple(x for x in a.loto_prefixes.split(",") if x)
for proto in protos:
    units = [(f"seed{s}", EV) for s in seeds] if proto == "split" else [(f"task_{e}", [e]) for e in EV]
    pn = names if proto == "split" else [n for n in names if n.startswith(lp)]
    for u, evs in units:
        f = out / proto / "_reference" / f"{u}_ranks.csv"
        if not f.exists():
            f.parent.mkdir(parents=True, exist_ok=True)
            pd.concat([ranks("logit", u, evs), ranks("baseline_global", u, evs)]).to_csv(f, index=False)
    for n in pn:
        todo = [(u, evs) for u, evs in units if not (out / proto / n / f"{u}_ranks.csv").exists()]
        if not todo: continue
        try: os.makedirs(Path(a.claims) / f"{proto}__{n}")
        except FileExistsError: continue
        ex = s2 / n / "expert_jacobians_fp32.npy"
        assert ex.exists(), f"no experts for {n}"
        E = np.load(ex); assert E.shape[0] == 8 and np.isfinite(E).all()
        for u, evs in todo:
            (out / proto / n).mkdir(parents=True, exist_ok=True)
            ranks(n, u, evs).to_csv(out / proto / n / f"{u}_ranks.csv", index=False)
print("controls stub done")
'''


def main():
    tmp = Path(tempfile.mkdtemp(prefix="mlselftest_"))
    wk = tmp / "workers"; wk.mkdir()
    for f in ("stage2_worker.py", "stage2b_controls.py"):
        shutil.copy(ROOT / f, wk / f)
    (wk / "stubdata.py").write_text(STUBDATA)
    (wk / "geometry_worker.py").write_text(GEOMETRY)
    (wk / "rlrp_worker.py").write_text(RLRP)
    (wk / "stage3_controls_worker.py").write_text(CONTROLS)
    pdir = tmp / "prompt_data"; pdir.mkdir()
    rec = lambda n: [{"input_ids": list(range(128))} for _ in range(n)]
    (pdir / "reference_4000.json").write_text(json.dumps({"role": "reference", "sequence_length": 128, "prompts": rec(10)}))
    (pdir / "query_1000.json").write_text(json.dumps({"role": "query", "sequence_length": 128, "prompts": rec(12)}))
    run = tmp / "run"
    sys.path.insert(0, str(HERE))
    import run_layers
    common = ["--base", str(tmp), "--run-dir", str(run), "--workers-dir", str(wk), "--prompt-dir", str(pdir),
              "--py", sys.executable, "--launcher", "local", "--world", "2", "--n-prompts", "6", "--seeds", "3",
              "--layers", "4,2", "--loto-layers", "4", "--min-free-gb", "0", "--poll-s", "0.2", "--repo-dir", str(tmp)]
    print("=== run 1: crash in the middle of R-LRP (layer 4)")
    os.environ["STUB_FAIL_AFTER"] = "1"
    rc = run_layers.main(common)
    assert rc == 1, rc
    assert not (run / "state" / "L04" / "rlrp.done").exists()
    assert (run / "state" / "L04" / "geo_tangent.done").exists(), "earlier steps must stay done"
    n1 = len(list((run / "work" / "L04" / "rlrp_out").glob("node_*/prompt_*_metadata.json")))
    print("prompts finished before the crash:", n1)
    print("=== run 2: resume")
    os.environ.pop("STUB_FAIL_AFTER")
    rc = run_layers.main(common)
    assert rc == 0, rc
    for L in (4, 2):
        assert not (run / "work" / f"L{L:02d}").exists(), "scratch must be deleted"
        r = run / "results" / f"L{L:02d}"
        assert (r / "recall10_long.csv").exists() and (r / "partitions" / "fisher_s0" / "labels.npy").exists()
        assert (r / "score" / "split" / "jpp_s2" / "seed4_ranks.csv").exists()
    assert (run / "results" / "L04" / "score" / "loto" / "fisher_s0").exists() and not (run / "results" / "L02" / "score" / "loto" / "fisher_s0").exists()
    assert not (run / "results" / "L04" / "score" / "residuals_cache.pt").exists()
    print("=== run 3: nothing left to do, STOP file honoured")
    assert run_layers.main(common) == 0
    run_layers.main(common + ["--status"])
    figs = sorted(p.name for p in (run / "figures").glob("*.png"))
    print("figures:", figs)
    assert len(figs) >= 6
    print((run / "REPORT.md").read_text()[:1500])
    d = json.loads((run / "results" / "L04" / "partitions" / "partition_diagnostics.json").read_text())
    print("ARI between seeds:", d["ari_between_seeds"])
    print("\nSELFTEST OK ->", run)
    if "--keep" not in sys.argv:
        pass
    return run


if __name__ == "__main__":
    main()
