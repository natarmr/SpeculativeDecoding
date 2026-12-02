"""Aggregate raw JSONL into paper-style tables (Table 2 / Table 4)."""

from __future__ import annotations

import csv
import glob
import json
import math
import os
from collections import defaultdict

from specdec.analysis import operations_factor, walltime_factor

ROOT = os.environ.get("SPECDEC_ROOT", "/content/specdec")
RAW = os.path.join(ROOT, "results", "raw")
OUT = os.path.join(ROOT, "results")

# Approximate parameter counts used only for the operations-factor estimate.
PARAMS = {"t5-small": 77e6, "t5-base": 250e6, "t5-large": 800e6}


def collect():
    groups = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(RAW, "*.jsonl"))):
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                groups[(r["task"], r["draft"], r["temp"], r["gamma"])].append(r)
    return groups


def mean(values):
    vals = [v for v in values if v is not None and math.isfinite(v)]
    return sum(vals) / len(vals) if vals else float("nan")


def main():
    groups = collect()
    table2, table4, full = [], [], []
    for (task, draft, temp, gamma), recs in sorted(groups.items()):
        n = len(recs)
        if n == 0:
            continue
        alpha = mean([r.get("alpha") for r in recs])
        c = mean([r.get("c") for r in recs])
        base_tpt = sum(r["baseline_sec"] for r in recs) / max(sum(r["baseline_tokens"] for r in recs), 1)
        hf_tpt = sum(r["hf_generate_sec"] for r in recs) / max(sum(r["hf_generate_tokens"] for r in recs), 1)
        spec_tpt = sum(r["spec_sec"] for r in recs) / max(sum(r["spec_tokens"] for r in recs), 1)
        speed = base_tpt / spec_tpt
        speed_hf = hf_tpt / spec_tpt
        accepted = mean([r.get("accepted_per_step") for r in recs])
        predicted = walltime_factor(alpha, gamma, c)
        dname = draft.split("/")[-1]
        chat = PARAMS.get(dname, 77e6) / PARAMS["t5-large"]
        ops = operations_factor(alpha, gamma, chat)
        table2.append([task, dname, temp, gamma, round(alpha, 3), round(speed, 2), n])
        table4.append([task, dname, temp, gamma, round(alpha, 3), round(c, 3),
                       round(predicted, 2), round(speed, 2)])
        full.append({
            "task": task, "draft": dname, "temp": temp, "gamma": gamma, "n": n,
            "alpha": alpha, "c": c, "accepted_per_step": accepted,
            "baseline_ms_per_token": 1000 * base_tpt,
            "hf_generate_ms_per_token": 1000 * hf_tpt,
            "spec_ms_per_token": 1000 * spec_tpt,
            "speed_vs_ours": speed, "speed_vs_hf": speed_hf,
            "predicted_speed": predicted, "operations_factor": ops,
        })

    def write_csv(name, header, rows):
        path = os.path.join(OUT, name)
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)
        print("wrote", path)

    write_csv("table2.csv", ["task", "draft", "temp", "gamma", "alpha", "speedup", "n"], table2)
    write_csv("table4.csv", ["task", "draft", "temp", "gamma", "alpha", "c", "exp", "emp"], table4)
    lm_rows = [r for r in table2 if r[0] == "lm"]
    if lm_rows:
        write_csv("table2_lm.csv", ["task", "draft", "temp", "gamma", "alpha", "speedup", "n"], lm_rows)
    path = os.path.join(OUT, "summary.md")
    with open(path, "w") as f:
        f.write("# Results (scaled-down replication)\n\n")
        f.write("| task | draft | T | gamma | n | alpha | c | acc/step | ours ms/tok | HF ms/tok | spec ms/tok | speed(ours) | speed(HF) | pred | ops |\n")
        f.write("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")
        for r in sorted(full, key=lambda x: (x["task"], x["draft"], x["temp"], x["gamma"])):
            f.write(
                f"| {r['task']} | {r['draft']} | {r['temp']:g} | {r['gamma']} | {r['n']} | "
                f"{r['alpha']:.3f} | {r['c']:.3f} | {r['accepted_per_step']:.2f} | "
                f"{r['baseline_ms_per_token']:.2f} | {r['hf_generate_ms_per_token']:.2f} | "
                f"{r['spec_ms_per_token']:.2f} | {r['speed_vs_ours']:.2f}x | {r['speed_vs_hf']:.2f}x | "
                f"{r['predicted_speed']:.2f}x | {r['operations_factor']:.2f}x |\n"
            )
    print("wrote", path)
    return full


if __name__ == "__main__":
    main()
