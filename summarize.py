"""
Turn results/*.csv into report tables + figures. Runs anywhere (login node or laptop): pandas + matplotlib only.

  python summarize.py --results results --out report_figs

Reads
  throughput_scale_<variant>_g<N>_b<B>_r<R>_<jobid>.csv   (jobs 10-15, 20-21)
  smi_<same run name>.csv                                  (nvidia-smi samples, first node)
  heldout_eval_v2*.csv (incl. per-user copies)             (jobs 40, 40b)
Writes
  scaling_runs.csv      one row per run (median steady-state seq/s, GPU util)
  scaling_table.csv     mean +- std over repeats, speedup + efficiency vs 1 GPU
  training_runs_throughput.csv   bc1/bc4/rl1/med4 steady-state seq/s (Medium vs Small cost)
  fig_strong.png, fig_weak.png, fig_heldout.png, fig_context.png
"""
import glob
import os
import re
from argparse import ArgumentParser

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#1a1a1a", "#6b6b6b", "#e6e6e6"
NAME_RE = re.compile(r"throughput_scale_(?P<variant>.+?)_g(?P<g>\d+)_b(?P<b>\d+)_r(?P<r>\d+)_(?P<job>\d+)\.csv$")
STEPS_PER_EPOCH = 5000


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.set_xlabel(xlabel, color=INK2); ax.set_ylabel(ylabel, color=INK2)
    ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2)


def load_runs(results):
    rows = []
    for path in glob.glob(os.path.join(results, "throughput_scale_*.csv")):
        m = NAME_RE.search(os.path.basename(path))
        if not m:
            continue
        df = pd.read_csv(path)
        if len(df) < 3:
            print(f"skip {path}: only {len(df)} windows (crashed run?)")
            continue
        run = os.path.basename(path)[len("throughput_"):-4]
        smi = os.path.join(results, f"smi_{run}.csv")
        util = mem = None
        if os.path.exists(smi):
            s = pd.read_csv(smi, header=None, names=["ts", "idx", "util", "mem_util", "mem_mb"], skipinitialspace=True)
            s = s[pd.to_numeric(s["util"], errors="coerce").notna()]
            s = s.iloc[len(s) // 10:]  # drop startup (dataset indexing, model init)
            util, mem = s["util"].astype(float).mean(), s["mem_mb"].astype(float).max() / 1024
        rows.append(dict(
            run=run, variant=m["variant"], n_gpus=int(m["g"]), batch_per_gpu=int(m["b"]), rep=int(m["r"]),
            global_batch=int(df["global_batch"].iloc[0]),
            seqs_per_sec=df["seqs_per_sec"].median(),          # median: robust to the data-loader stall windows
            seqs_per_sec_min=df["seqs_per_sec"].min(),
            stall_windows=int((df["seqs_per_sec"] < 0.8 * df["seqs_per_sec"].median()).sum()),
            windows=len(df), peak_mem_gb=df["peak_mem_gb_rank0"].max(),
            gpu_util_pct=util, smi_mem_gb=mem,
        ))
    return pd.DataFrame(rows)


def scaling_table(runs):
    g = runs.groupby(["variant", "n_gpus", "batch_per_gpu", "global_batch"])["seqs_per_sec"]
    t = g.agg(["mean", "std", "count"]).reset_index()
    t["gpu_util_pct"] = runs.groupby(["variant", "n_gpus", "batch_per_gpu", "global_batch"])["gpu_util_pct"].mean().values
    out = []
    for variant, sub in t.groupby("variant"):
        # strong: fixed global batch; weak: fixed per-GPU batch. Baseline = 1-GPU row with matching key.
        for _, r in sub.iterrows():
            base_s = sub[(sub.n_gpus == 1) & (sub.global_batch == r.global_batch)]
            base_w = sub[(sub.n_gpus == 1) & (sub.batch_per_gpu == r.batch_per_gpu)]
            d = r.to_dict()
            if len(base_s):
                d["strong_speedup"] = r["mean"] / base_s["mean"].iloc[0]
                d["strong_eff"] = d["strong_speedup"] / r.n_gpus
            if len(base_w):
                d["weak_speedup"] = r["mean"] / base_w["mean"].iloc[0]
                d["weak_eff"] = d["weak_speedup"] / r.n_gpus
            out.append(d)
    return pd.DataFrame(out).sort_values(["variant", "global_batch", "n_gpus"])


def plot_scaling(table, kind, key, value, path):
    sub = table[(table[key] == value) & table[f"{kind}_speedup"].notna()]
    if sub.empty:
        return
    fig, ax = plt.subplots(figsize=(5.2, 4))
    ns = sorted(sub.n_gpus.unique())
    ax.plot(ns, ns, ls="--", lw=1.2, color=INK2, label="ideal")
    for i, (variant, v) in enumerate(sub.groupby("variant")):
        v = v.sort_values("n_gpus")
        c = SERIES[i % len(SERIES)]
        ax.plot(v.n_gpus, v[f"{kind}_speedup"], marker="o", ms=7, lw=2, color=c, label=variant)
        last = v.iloc[-1]
        ax.annotate(f"{last[f'{kind}_eff']:.0%}", (last.n_gpus, last[f"{kind}_speedup"]),
                    textcoords="offset points", xytext=(6, -4), color=INK, fontsize=9)
    ax.set_xticks(ns)
    label = f"global batch {value}" if kind == "strong" else f"{value} per GPU"
    style(ax, f"{kind.capitalize()} scaling ({label})", "A100 GPUs", "speedup vs 1 GPU")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)
    print("wrote", path)


def plot_heldout(h, out):
    h = h[(h.clean == True) & (h.max_seq_len == 200) & (h.min_date.isna() | (h.min_date == ""))]  # noqa: E712
    ours = h[~h.model.isin(["SmallIL", "SmallRL", "MediumIL", "MediumRL"])]
    refs = h[h.model.isin(["SmallIL", "SmallRL", "MediumIL", "MediumRL"])]
    if ours.empty:
        return
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for i, (m, d) in enumerate(ours.groupby("model")):
        d = d.drop_duplicates("epoch", keep="last").sort_values("epoch")
        ax.plot(d.epoch * STEPS_PER_EPOCH / 1000, d.top1 * 100, marker="o", ms=6, lw=2, color=SERIES[i], label=m)
    for j, (m, d) in enumerate(refs.groupby("model")):
        y = d.top1.iloc[-1] * 100
        ax.axhline(y, ls=":", lw=1.2, color=INK2)
        ax.annotate(f"released {m} {y:.1f}%", (ax.get_xlim()[0], y), textcoords="offset points",
                    xytext=(4, 3 + 9 * (j % 2)), color=INK2, fontsize=8)
    style(ax, "Held-out top-1 action accuracy (clean test split)", "training steps (thousands)", "top-1 accuracy (%)")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_heldout.png"), dpi=200); plt.close(fig)
    print("wrote", os.path.join(out, "fig_heldout.png"))


def plot_context(h, out):
    c = h[h.max_seq_len != 200]
    if c.empty:
        return
    models = c.model.unique()
    c = h[h.model.isin(models) & (h.clean == True)]  # noqa: E712
    fig, ax = plt.subplots(figsize=(5.2, 4))
    for i, (m, d) in enumerate(c.groupby("model")):
        d = d[d.epoch == d.epoch.max()].drop_duplicates("max_seq_len", keep="last").sort_values("max_seq_len")
        ax.plot(d.max_seq_len, d.top1 * 100, marker="o", ms=6, lw=2, color=SERIES[i], label=m)
    ax.set_xscale("log"); ax.set_xticks([10, 25, 50, 100, 200]); ax.set_xticklabels(["10", "25", "50", "100", "200"])
    style(ax, "How much battle history the policy uses", "visible turns (context length)", "top-1 accuracy (%)")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_context.png"), dpi=200); plt.close(fig)
    print("wrote", os.path.join(out, "fig_context.png"))


def main():
    p = ArgumentParser()
    p.add_argument("--results", default=os.environ.get("RESULTS_DIR", "results"))
    p.add_argument("--out", default="report_figs")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    runs = load_runs(a.results)
    if not runs.empty:
        runs.sort_values(["variant", "n_gpus", "global_batch", "rep"]).to_csv(os.path.join(a.out, "scaling_runs.csv"), index=False)
        t = scaling_table(runs)
        t.to_csv(os.path.join(a.out, "scaling_table.csv"), index=False)
        with pd.option_context("display.width", 200, "display.max_columns", 20):
            print(t.round(3).to_string(index=False))
        # ablations: each non-base variant vs base at the same (n_gpus, batch_per_gpu)
        base = t[t.variant == "base"].set_index(["n_gpus", "batch_per_gpu"])["mean"]
        abl = t[~t.variant.isin(["base", "medium"])].copy()
        if not abl.empty:
            abl["vs_base"] = [r["mean"] / base.get((r.n_gpus, r.batch_per_gpu), float("nan")) for _, r in abl.iterrows()]
            abl[["variant", "n_gpus", "batch_per_gpu", "mean", "std", "vs_base"]].to_csv(
                os.path.join(a.out, "ablation_table.csv"), index=False)
            print(abl[["variant", "n_gpus", "batch_per_gpu", "mean", "vs_base"]].round(3).to_string(index=False))
        plot_scaling(t[t.variant.isin(["base", "medium"])], "strong", "global_batch", 64, os.path.join(a.out, "fig_strong.png"))
        plot_scaling(t, "weak", "batch_per_gpu", 32, os.path.join(a.out, "fig_weak.png"))

    # full training runs (not scale_*): steady-state throughput per run, e.g. Medium vs Small at 4 GPUs
    tr = []
    for path in glob.glob(os.path.join(a.results, "throughput_*.csv")):
        run = os.path.basename(path)[len("throughput_"):-4]
        if run.startswith(("scale_", "prof")):
            continue
        df = pd.read_csv(path)
        if len(df):
            tr.append(dict(run=run, n_gpus=int(df.n_gpus.iloc[0]), global_batch=int(df.global_batch.iloc[0]),
                           seqs_per_sec_median=df.seqs_per_sec.median(), windows=len(df),
                           peak_mem_gb=df.peak_mem_gb_rank0.max()))
    if tr:
        tr = pd.DataFrame(tr).sort_values("run")
        tr.to_csv(os.path.join(a.out, "training_runs_throughput.csv"), index=False)
        print(tr.round(2).to_string(index=False))

    hps = sorted(glob.glob(os.path.join(a.results, "heldout_eval_v2*.csv")))
    if hps:
        h = pd.concat([pd.read_csv(f) for f in hps], ignore_index=True)
        plot_heldout(h, a.out)
        plot_context(h, a.out)


if __name__ == "__main__":
    main()
