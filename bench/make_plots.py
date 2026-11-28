"""Plots of alpha and measured speedup vs gamma."""

from __future__ import annotations

import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from bench.make_tables import collect, mean


ROOT = os.environ.get("SPECDEC_ROOT", "/content/specdec")
OUT = os.path.join(ROOT, "results", "plots")


def main():
    os.makedirs(OUT, exist_ok=True)
    groups = collect()
    data = defaultdict(lambda: defaultdict(list))
    for (task, draft, temp, gamma), recs in groups.items():
        base_tpt = sum(r["baseline_sec"] for r in recs) / max(sum(r["baseline_tokens"] for r in recs), 1)
        spec_tpt = sum(r["spec_sec"] for r in recs) / max(sum(r["spec_tokens"] for r in recs), 1)
        data[(task, temp)][draft.split("/")[-1]].append((
            gamma,
            mean([r.get("alpha") for r in recs]),
            base_tpt / spec_tpt,
        ))
    for metric, idx, ylabel, fname in (
        ("alpha", 1, "alpha (measured)", "alpha_vs_gamma.png"),
        ("speedup", 2, "speedup vs baseline (measured)", "speedup_vs_gamma.png"),
    ):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
        for ax, task in zip(axes, ("ende", "cnn_dm")):
            for temp in (0.0, 1.0):
                for draft, pts in sorted(data[(task, temp)].items()):
                    pts = sorted(pts)
                    g = [p[0] for p in pts]
                    y = [p[idx] for p in pts]
                    ax.plot(g, y, marker="o", label=f"{draft}, T={temp:g}")
            ax.set_title(task)
            ax.set_xlabel("gamma")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        fig.tight_layout()
        path = os.path.join(OUT, fname)
        fig.savefig(path, dpi=150)
        print("wrote", path)
        plt.close(fig)


if __name__ == "__main__":
    main()
