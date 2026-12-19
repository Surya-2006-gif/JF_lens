#!/usr/bin/env python
"""Resumable multi-layer driver for the JF-lens experiments (Qwen3.5-9B on Airawat, or any Slurm/local box).

For every layer in --layers it runs, in order (each step leaves a marker; a finished step is never repeated):
  geo_extract  geo_merge  geo_twonn  geo_tangent   activations, intrinsic dimension, tangent bases
  rlrp                                              R-LRP Jacobians + Fisher pullbacks + probabilities (per-prompt resumable)
  prep                                              Stage-2 node table + union kNN graph
  partitions                                        labels for bhatt/euclid/fisher (5 seeds), J++ k-means, raw k-means, random null + experts
  score                                             learn weights + recall@10 on the 5 evals (5 split seeds; LOTO on chosen layers)
  analyze                                           small per-layer tables
  cleanup                                           delete activations / Jacobians / tangent bases / probabilities / experts
Layer results (permanent, small): <run>/results/L<layer>/ ; heavy scratch (deleted): <run>/work/L<layer>/
Stop any time (Ctrl-C, Slurm time limit, `touch <run>/STOP`); rerun the same command to resume.
"""
import argparse, json, os, shutil, signal, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVALS = ["association", "multihop", "multilingual", "poetry", "typo"]
LOTO_PREFIXES = "bhatt_s0,euclid_s0,fisher_s0,jpp_s0,kmx_s0,rand_s0"
STEPS = ["geo_extract", "geo_merge", "geo_twonn", "geo_tangent", "rlrp", "prep", "partitions", "score", "analyze", "cleanup"]
# conservative minutes (4 A100) used only to decide whether a non-resumable step still fits before --deadline-hours
EST_MIN = {"geo_extract": 14, "geo_merge": 4, "geo_twonn": 5, "geo_tangent": 5, "prep": 10, "partitions": 90, "score": 45,
           "analyze": 2, "cleanup": 15, "rlrp": 0}
EXIT_PAUSED = 3


def now():
    return time.strftime("%F %T")


def log(*a):
    print(now(), *a, flush=True)


class Paused(Exception):
    pass


class Run:
    def __init__(self, a):
        self.a = a
        self.base = Path(a.base)
        self.run = Path(a.run_dir) if a.run_dir else self.base / "multilayer_run"
        self.workers = Path(a.workers_dir) if a.workers_dir else (HERE.parent if (HERE.parent / "stage2_worker.py").exists() else HERE)
        self.py = a.py or str(self.base / "venv/bin/python")
        self.repo = a.repo_dir or str(self.base / "jpp_lens")
        self.hf = a.hf_home or str(self.base / "hf_cache")
        self.logs = self.run / "logs"
        self.t_start = time.time()
        self.deadline = self.t_start + a.deadline_hours * 3600 if a.deadline_hours else None
        self.procs = []
        for d in (self.run, self.logs, self.run / "data", self.run / "shared", self.run / "figures"):
            d.mkdir(parents=True, exist_ok=True)
        (self.run / "config.json").write_text(json.dumps(vars(a), indent=1))

    # ------------------------------------------------------------------ paths
    def W(self, L):
        return self.run / "work" / f"L{L:02d}"

    def R(self, L):
        return self.run / "results" / f"L{L:02d}"

    def done_f(self, L, step):
        return self.W(L).parent.parent / "state" / f"L{L:02d}" / f"{step}.done"

    def is_done(self, L, step):
        return self.done_f(L, step).exists()

    def mark(self, L, step, seconds, extra=None):
        f = self.done_f(L, step)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"finished": now(), "seconds": round(seconds, 1), **(extra or {})}))
        tf = self.R(L) / "timing.json"
        tf.parent.mkdir(parents=True, exist_ok=True)
        t = json.loads(tf.read_text()) if tf.exists() else {}
        t[step] = t.get(step, 0) + round(seconds, 1)
        tf.write_text(json.dumps(t, indent=1))

    # ------------------------------------------------------------------ control
    def check_stop(self):
        if (self.run / "STOP").exists():
            raise Paused("STOP file found")
        if self.deadline and time.time() > self.deadline:
            raise Paused("deadline reached")

    def fits(self, step):
        if not self.deadline:
            return True
        need = EST_MIN.get(step, 0) * 60
        hist = []
        for f in (self.run / "results").glob(f"L*/timing.json"):
            t = json.loads(f.read_text())
            if step in t:
                hist.append(t[step])
        if hist:
            need = max(hist) * 1.15
        return time.time() + need < self.deadline

    # ------------------------------------------------------------------ process launching
    def launch(self, tag, argv, ntasks, L, gpu=True, wait=True, extra_env=None):
        """Run `argv` (a list: python script + args) on ntasks tasks; returns after all finish. Raises on failure / pause."""
        lg = self.logs / f"L{L:02d}"
        lg.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, OMP_NUM_THREADS="1", PYTHONUNBUFFERED="1", **(extra_env or {}))
        if self.a.launcher == "srun":
            cmd = [self.a.srun, "--export=ALL", "--overlap", f"--nodes={ntasks}", f"--ntasks={ntasks}", "--ntasks-per-node=1"]
            if gpu:
                cmd.append("--gres=gpu:1")
            cmd += ["--kill-on-bad-exit=1", "-J", f"ml{L:02d}-{tag}", "-o", str(lg / f"{tag}_%t.log"), self.py, *argv]
            procs = [subprocess.Popen(cmd, env=env, cwd=self.workers, stdout=open(lg / f"{tag}_launcher.log", "w"),
                                      stderr=subprocess.STDOUT, start_new_session=True)]
        else:                                              # local: one process per task (sequential stand-in for srun)
            procs = []
            for r in range(ntasks):
                e = dict(env, SLURM_PROCID=str(r), SLURM_NTASKS=str(ntasks))
                procs.append(subprocess.Popen([self.py, *argv], env=e, cwd=self.workers,
                                              stdout=open(lg / f"{tag}_{r}.log", "w"), stderr=subprocess.STDOUT,
                                              start_new_session=True))
        self.procs += procs
        try:
            while any(p.poll() is None for p in procs):
                try:
                    self.check_stop()
                except Paused:
                    self.kill(procs)
                    raise
                time.sleep(self.a.poll_s)
        except KeyboardInterrupt:
            self.kill(procs)
            raise Paused("keyboard interrupt")
        bad = [p.returncode for p in procs if p.returncode != 0]
        if bad:
            tails = []
            for f in sorted(lg.glob(f"{tag}_*.log"))[:4]:
                t = f.read_text(errors="replace")
                i = t.rfind("Traceback")
                tails.append(f"--- {f.name} ---\n" + (t[i:i + 1500] if i >= 0 else t[-800:]))
            raise RuntimeError(f"step '{tag}' failed (exit codes {bad})\n" + "\n".join(tails))

    def kill(self, procs):
        for p in procs:
            if p.poll() is None:
                try:
                    os.killpg(os.getpgid(p.pid), signal.SIGTERM)
                except Exception:
                    p.terminate()
        t0 = time.time()
        while any(p.poll() is None for p in procs) and time.time() - t0 < 60:
            time.sleep(1)
        for p in procs:
            if p.poll() is None:
                try:
                    os.killpg(os.getpgid(p.pid), signal.SIGKILL)
                except Exception:
                    p.kill()

    # ------------------------------------------------------------------ data
    def prepare_data(self):
        """data/reference_*.json = reference prompts; data/query.json = first n_prompts query prompts (same wrapper format)."""
        d = self.run / "data"
        pd_ = Path(self.a.prompt_dir) if self.a.prompt_dir else self.base / "prompt_data"
        ref = d / "reference.json"
        if not ref.exists():
            src = pd_ / "reference.json"
            src = src if src.exists() else sorted(pd_.glob("reference*.json"))[0]
            shutil.copy(src, ref)
        q = d / "query.json"
        n = self.a.n_prompts

        def count(o):
            return len(o["prompts"]) if isinstance(o, dict) and "prompts" in o else len(o)

        # The geometry steps (activations, TwoNN, tangent bases) use the FULL query file (1000 prompts); R-LRP and everything after it
        # use only its first --n-prompts. So the file is copied whole, never trimmed.
        src = pd_ / "query.json"
        src = src if src.exists() else sorted(pd_.glob("query*.json"))[0]
        n_src = count(json.loads(src.read_text()))
        if n_src < n:
            raise RuntimeError(f"{src} holds {n_src} prompts, fewer than --n-prompts {n}")
        if not q.exists() or count(json.loads(q.read_text())) != n_src:
            shutil.copy(src, q)                              # also replaces a stale or previously trimmed copy
        return d

    # ------------------------------------------------------------------ steps
    def common_geo(self, L):
        g = self.W(L) / "geometry_out"
        return ["--model-id", self.a.model_id, "--hf-home", self.hf, "--data-dir", str(self.run / "data"),
                "--output-dir", str(g), "--layer", str(L), "--world-size", str(self.a.world)]

    def geo(self, L, mode, ntasks, gpu, extra=()):
        self.launch(f"geo_{mode}", [str(self.workers / "geometry_worker.py"), "--mode", mode, *self.common_geo(L), *extra],
                    ntasks, L, gpu=gpu)

    def step_geo_extract(self, L):
        self.geo(L, "extract", self.a.world, True, ["--batch-size", "8"])

    def step_geo_merge(self, L):
        self.geo(L, "merge", 1, False, ["--tokens", "128", "--skip-tokens", "1"])

    def step_geo_twonn(self, L):
        self.geo(L, "twonn", self.a.world, True, ["--twonn-sample-size", "50000"])
        self.geo(L, "twonn-agg", 1, False)
        f = self.W(L) / "geometry_out" / "twonn" / "twonn_summary.json"
        if not f.exists():
            cands = list((self.W(L) / "geometry_out").rglob("twonn_summary.json"))
            f = cands[0] if cands else None
        if f is None:
            raise FileNotFoundError("twonn_summary.json not produced")
        self.R(L).mkdir(parents=True, exist_ok=True)
        shutil.copy(f, self.R(L) / "twonn_summary.json")

    def step_geo_tangent(self, L):
        self.geo(L, "tangent", self.a.world, True, ["--k", "200", "--skip-tokens", "1", "--center", "point"])
        n = len(list((self.W(L) / "geometry_out" / "tangent_bases").glob(f"prompt_*_layer{L}.pt")))
        if n < self.a.n_prompts:
            raise RuntimeError(f"expected {self.a.n_prompts} tangent files for layer {L}, found {n}")

    def rlrp_complete(self, L):
        out = self.W(L) / "rlrp_out"
        have = {k: {int(p.name.split("_")[1]) for p in out.glob(f"node_*/prompt_*_{k}")}
                for k in ("metadata.json", "Fisher_by_source.pt", "probabilities.npy", "Jbar_by_source.npy")}
        need = set(range(self.a.n_prompts))
        return all(need <= v for v in have.values()), {k: len(need - v) for k, v in have.items()}

    def step_rlrp(self, L):
        out = self.W(L) / "rlrp_out"
        out.mkdir(parents=True, exist_ok=True)
        for mk in (out / "done").glob("rlrp_rank*"):
            mk.unlink()                                    # worker markers must not block a resume
        ok, missing = self.rlrp_complete(L)
        if not ok:
            self.launch("rlrp", [str(self.workers / "rlrp_worker.py"), "--model-id", self.a.model_id, "--hf-home", self.hf,
                                 "--prompt-file", str(self.run / "data" / "query.json"), "--first-prompt", "0",
                                 "--n-prompts", str(self.a.n_prompts), "--output-dir", str(out), "--source-layer", str(L),
                                 "--q-mode", "per_token", "--q-dir", str(self.W(L) / "geometry_out" / "tangent_bases"),
                                 "--what", "both", "--skip-first-source", "1", "--jvp-lanes", "8", "--vocab-chunk", "8192",
                                 "--cache-probs", "--prob-cache-dtype", "float32"], self.a.world, L, gpu=True)
        ok, missing = self.rlrp_complete(L)
        if not ok:
            raise RuntimeError(f"R-LRP finished but files are missing: {missing}")
        bad = []
        for mp in sorted(out.glob("node_*/prompt_*_metadata.json")):
            m = json.loads(mp.read_text())
            g = m.get("gates", {})
            dual = g.get("duality", {}).get("rel_err", 0.0)
            if dual > 1e-3 or m.get("fisher_min_eig_ratio", 0.0) < -1e-6:
                bad.append(m.get("prompt_index"))
        (self.R(L)).mkdir(parents=True, exist_ok=True)
        (self.R(L) / "rlrp_gates.json").write_text(json.dumps({"prompts_failing_gates": bad}))
        if bad and not self.a.ignore_gate_failures:
            raise RuntimeError(f"layer {L}: {len(bad)} prompts fail the R-LRP gates (e.g. {bad[:5]}); "
                               f"rerun with --ignore-gate-failures to continue anyway")

    def s2args(self, L):
        return ["--stage1-dir", str(self.W(L) / "rlrp_out"), "--geometry-dir", str(self.W(L) / "geometry_out"),
                "--out-dir", str(self.W(L) / "stage2_out"), "--n-prompts", str(self.a.n_prompts), "--tokens", "128"]

    def step_prep(self, L):
        (self.W(L) / "stage2_out").mkdir(parents=True, exist_ok=True)
        self.launch("prep", [str(self.workers / "stage2_worker.py"), "prep", *self.s2args(L), "--k", "200",
                             "--stage1-world", str(self.a.world)], 1, L, gpu=True)

    def step_partitions(self, L):
        self.launch("partitions", [str(HERE / "ml_partitions.py"), "--stage1-dir", str(self.W(L) / "rlrp_out"),
                                   "--stage1-world", str(self.a.world), "--stage2-dir", str(self.W(L) / "stage2_out"),
                                   "--workers-dir", str(self.workers), "--n-seeds", str(self.a.seeds)], 1, L, gpu=True)

    def partition_names(self, L):
        s2 = self.W(L) / "stage2_out"
        return sorted(p.name for p in s2.iterdir() if p.is_dir() and (p / "labels.npy").exists()) if s2.exists() else []

    def expected_missing(self, L, protocol_loto):
        sc = self.R(L) / "score"
        miss = []
        for n in self.partition_names(L):
            for s in range(5):
                if not (sc / "split" / n / f"seed{s}_ranks.csv").exists():
                    miss.append(f"split/{n}/seed{s}")
        for s in range(5):
            if not (sc / "split" / "_reference" / f"seed{s}_ranks.csv").exists():
                miss.append(f"split/_reference/seed{s}")
        if protocol_loto:
            ref = sorted((sc / "loto" / "_reference").glob("task_*_ranks.csv")) if (sc / "loto").exists() else []
            tasks = [f.name[len("task_"):-len("_ranks.csv")] for f in ref] or ["?"]
            for n in LOTO_PREFIXES.split(","):
                for t in tasks:
                    if not (sc / "loto" / n / f"task_{t}_ranks.csv").exists():
                        miss.append(f"loto/{n}/{t}")
        return miss

    def loto_on(self, L):
        s = self.a.loto_layers
        return s == "all" or (s != "none" and L in {int(x) for x in s.split(",") if x})

    def score_args(self, L, protocol, claims, prefixes):
        a = [str(self.workers / "stage3_controls_worker.py"), "--repo-dir", self.repo,
             "--stage2-dir", str(self.W(L) / "stage2_out"), "--out-dir", str(self.R(L) / "score"),
             "--model-id", self.a.model_id, "--hf-home", self.hf, "--layer", str(L), "--protocol", protocol,
             "--seeds", "0,1,2,3,4", "--n-prompts", str(self.a.n_prompts), "--claims", str(claims), "--shard", "auto",
             "--allow-missing", "--loto-rand-draws", "1", "--loto-prefixes", LOTO_PREFIXES]
        if prefixes:
            a += ["--name-prefixes", prefixes]
        return a

    def step_score(self, L):
        sc = self.R(L) / "score"
        sc.mkdir(parents=True, exist_ok=True)
        shared = self.run / "shared" / "model_correctness.csv"
        if shared.exists() and not (sc / "model_correctness.csv").exists():
            shutil.copy(shared, sc / "model_correctness.csv")
        protocol = "both" if self.loto_on(L) else "split"
        loto = protocol == "both"
        if self.expected_missing(L, loto):
            # one worker first: grades items / records residuals / writes the reference lenses (no write races), then all workers
            for tag, nt, pre in (("score_warm", 1, "fisher_s0"), ("score", self.a.world, "")):
                if not self.expected_missing(L, loto):
                    break
                if tag == "score_warm" and (sc / "residuals_cache.pt").exists():
                    continue                                   # already grading/residuals done by an earlier (interrupted) run
                claims = self.W(L) / f"claims_{tag}"
                shutil.rmtree(claims, ignore_errors=True)  # stale claims from an interrupted run must not hide unfinished work
                claims.mkdir(parents=True)
                self.launch(tag, self.score_args(L, protocol, claims, pre), nt, L, gpu=True)
                if tag == "score_warm" and (sc / "model_correctness.csv").exists() and not shared.exists():
                    shutil.copy(sc / "model_correctness.csv", shared)
        miss = self.expected_missing(L, loto)
        if miss:
            raise RuntimeError(f"layer {L}: {len(miss)} scoring units missing after the run (e.g. {miss[:4]})")

    def step_analyze(self, L):
        sys.path.insert(0, str(HERE))
        import ml_analyze
        ml_analyze.layer_tables(self.R(L), L)
        s2 = self.W(L) / "stage2_out"
        dst = self.R(L) / "partitions"
        dst.mkdir(parents=True, exist_ok=True)
        for n in self.partition_names(L):
            (dst / n).mkdir(exist_ok=True)
            shutil.copy(s2 / n / "labels.npy", dst / n / "labels.npy")
            if (s2 / n / "report.json").exists():
                shutil.copy(s2 / n / "report.json", dst / n / "report.json")
        for f in ("partition_diagnostics.json", "partitions_meta.json"):
            if (s2 / f).exists():
                shutil.copy(s2 / f, dst / f)
        if (s2 / "common" / "nodes.npy").exists():
            shutil.copy(s2 / "common" / "nodes.npy", dst / "nodes.npy")
        if (s2 / "common" / "common_config.json").exists():
            shutil.copy(s2 / "common" / "common_config.json", self.R(L) / "common_config.json")

    def step_cleanup(self, L):
        if self.a.keep_heavy:
            log(f"[L{L}] --keep-heavy: leaving {self.W(L)} in place")
            return
        if not self.is_done(L, "analyze"):
            raise RuntimeError("refusing to clean up before the analysis step finished")
        miss = self.expected_missing(L, self.loto_on(L))
        if miss:
            raise RuntimeError(f"refusing to clean up: {len(miss)} scoring units missing (e.g. {miss[:3]})")
        for f in ("residuals_cache.pt",):
            (self.R(L) / "score" / f).unlink(missing_ok=True)
        size = sum(f.stat().st_size for f in self.W(L).rglob("*") if f.is_file()) / 2**30
        shutil.rmtree(self.W(L), ignore_errors=True)
        log(f"[L{L}] cleanup: removed {size:.0f} GiB of scratch (activations, tangent bases, Jacobians, probabilities, experts)")

    # ------------------------------------------------------------------ main loop
    def run_layer(self, L):
        if self.is_done(L, "cleanup"):
            return
        free = shutil.disk_usage(self.run).free / 2**30
        if not self.is_done(L, "rlrp") and free < self.a.min_free_gb:
            raise RuntimeError(f"only {free:.0f} GiB free in {self.run}; a layer needs about {self.a.min_free_gb} GiB "
                               f"(Jbar alone is ~{self.a.n_prompts * 4.3:.0f} GiB). Free space or lower --n-prompts / --min-free-gb")
        self.W(L).mkdir(parents=True, exist_ok=True)
        self.R(L).mkdir(parents=True, exist_ok=True)
        for step in STEPS:
            if self.is_done(L, step):
                continue
            self.check_stop()
            if not self.fits(step):
                raise Paused(f"not enough time left before the deadline for step {step}")
            log(f"[L{L}] ---- {step} ----")
            t0 = time.time()
            getattr(self, f"step_{step}")(L)
            self.mark(L, step, time.time() - t0)
            log(f"[L{L}] {step} done in {(time.time() - t0) / 60:.1f} min")

    def status(self):
        rows = []
        for L in self.layers():
            rows.append((L, [("x" if self.is_done(L, s) else ".") for s in STEPS]))
        print("layer  " + " ".join(f"{s[:6]:>6}" for s in STEPS))
        for L, r in rows:
            print(f"L{L:02d}    " + " ".join(f"{c:>6}" for c in r))
        n = len(list((self.run / "results").glob("L*/recall10_long.csv")))
        print(f"\nlayers with results tables: {n}/{len(self.layers())}")
        for L in self.layers():
            t = self.R(L) / "timing.json"
            if t.exists():
                tt = json.loads(t.read_text())
                print(f"L{L:02d} hours so far: {sum(tt.values()) / 3600:.2f}   " + ", ".join(f"{k} {v / 60:.0f}m" for k, v in tt.items()))
        if self.rlrp_progress():
            print(self.rlrp_progress())

    def rlrp_progress(self):
        for L in self.layers():
            out = self.W(L) / "rlrp_out"
            if out.exists() and not self.is_done(L, "rlrp"):
                n = len(list(out.glob("node_*/prompt_*_metadata.json")))
                return f"R-LRP layer {L}: {n}/{self.a.n_prompts} prompts finished"
        return ""

    def layers(self):
        return [int(x) for x in self.a.layers.split(",") if x]

    def go(self):
        if not self.a.skip_data:
            self.prepare_data()
        failures = {}
        for L in self.layers():
            try:
                self.run_layer(L)
            except Paused as e:
                log(f"PAUSED ({e}). Rerun the same command to resume.")
                return EXIT_PAUSED
            except Exception as e:                           # noqa
                failures[L] = str(e)
                (self.R(L)).mkdir(parents=True, exist_ok=True)
                (self.R(L) / "error.txt").write_text(f"{now()}\n{e}")
                log(f"[L{L}] FAILED: {str(e)[:1500]}")
                if not self.a.keep_going:
                    return 1
        if not failures:
            try:
                sys.path.insert(0, str(HERE))
                import ml_analyze
                ml_analyze.aggregate(self.run, self.layers())
            except Exception as e:                         # noqa
                log(f"aggregate failed: {e}")
        else:
            log(f"layers with failures: {sorted(failures)}")
        return 0 if not failures else 1


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="/nlsasfs/home/isea/isea15/JF_lens")
    ap.add_argument("--run-dir", default=None, help="default: <base>/multilayer_run")
    ap.add_argument("--workers-dir", default=None, help="folder with geometry_worker.py, rlrp_worker.py, stage2*_worker.py, stage3*_worker.py")
    ap.add_argument("--layers", default=",".join(str(l) for l in range(30, 1, -2)),
                    help="comma list; default 30,28,...,2 (cheapest R-LRP first). Add 0 if you want it")
    ap.add_argument("--world", type=int, default=4, help="GPUs / nodes")
    ap.add_argument("--n-prompts", type=int, default=100)
    ap.add_argument("--seeds", type=int, default=5, help="clustering seeds per method (the 5 eval-split seeds are fixed at 0-4)")
    ap.add_argument("--model-id", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--prompt-dir", default=None)
    ap.add_argument("--py", default=None)
    ap.add_argument("--repo-dir", default=None, help="jpp_lens checkout")
    ap.add_argument("--hf-home", default=None)
    ap.add_argument("--launcher", choices=["srun", "local"], default="srun")
    ap.add_argument("--srun", default="/opt/slurm-20.11.7/bin/srun")
    ap.add_argument("--loto-layers", default="6,12,20,26", help="comma list, 'all' or 'none': layers that also run leave-one-task-out")
    ap.add_argument("--deadline-hours", type=float, default=0, help="stop cleanly after this many hours (e.g. your Slurm time limit minus 0.3)")
    ap.add_argument("--min-free-gb", type=float, default=520)
    ap.add_argument("--poll-s", type=float, default=15)
    ap.add_argument("--keep-going", action="store_true", help="continue with the next layer after a failure")
    ap.add_argument("--keep-heavy", action="store_true", help="do not delete scratch after a layer (debugging)")
    ap.add_argument("--ignore-gate-failures", action="store_true")
    ap.add_argument("--skip-data", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--aggregate", action="store_true", help="only rebuild the combined tables and figures")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse(argv)
    r = Run(a)
    if a.status:
        r.status()
        return 0
    if a.aggregate:
        sys.path.insert(0, str(HERE))
        import ml_analyze
        ml_analyze.aggregate(r.run, r.layers())
        return 0
    (r.run / "STOP").unlink(missing_ok=True)
    log(f"run dir {r.run} | layers {r.layers()} | launcher {a.launcher} | workers {r.workers}")
    return r.go()


if __name__ == "__main__":
    sys.exit(main())
