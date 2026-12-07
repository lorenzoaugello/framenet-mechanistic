#!/usr/bin/env python3
"""Analyze factorial interactions from run_fe_subset_patch_experiment.py.

The runner stores normalized denoising and noising effects at each layer.
This script joins the seven FE-subset interventions by matched prompt pair and
computes pairwise and three-way interaction contrasts. It bootstraps matched
prompt-pair clusters for uncertainty intervals.

Example:
  python analyze_fe_subset_interactions.py \
    --run-dir frames_multilingual_output/runs/fe_factorial_v1
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


SINGLE_GROUPS = ["unit_0", "unit_1", "unit_2"]
PAIR_GROUPS = ["pair_0_1", "pair_0_2", "pair_1_2"]
ALL_GROUPS = SINGLE_GROUPS + PAIR_GROUPS + ["all_units"]


def load_measure(run_dir: Path, measure: str) -> pd.DataFrame:
    paths = sorted(run_dir.rglob(f"{measure}.csv.gz"))
    if not paths:
        raise FileNotFoundError(f"No {measure}.csv.gz files found under {run_dir}")
    data = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    required = {"item_id", "model", "lang", "seed", "group", "layer", "effect"}
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError(f"{measure} output is missing columns: {', '.join(missing)}")
    data = data[data["group"].isin(ALL_GROUPS)].copy()
    if data.empty:
        raise ValueError(f"No factorial FE groups found in {measure}; use the new runner.")
    # A resumed run can contain duplicate appended rows if it was interrupted
    # between writing the two direction files. Keep one row per intervention.
    keys = [c for c in ("item_id", "model", "lang", "seed", "level_id", "k", "group", "layer") if c in data]
    return data.drop_duplicates(keys, keep="last")


def make_item_effects(data: pd.DataFrame, measure: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    index = [c for c in ("item_id", "frame_pair", "model", "lang", "seed", "level_id", "k",
                         "subset_mask", "component_ids_A", "component_ids_B", "layer") if c in data]
    wide = data.pivot_table(index=index, columns="group", values="effect", aggfunc="mean").reset_index()
    wide.columns.name = None
    absent = [g for g in ALL_GROUPS if g not in wide.columns]
    if absent:
        raise ValueError(f"Missing required subset intervention groups in {measure}: {absent}")

    interactions = wide[index].copy()
    interactions["measure"] = measure
    interactions["pair_interaction_0_1"] = wide["pair_0_1"] - wide["unit_0"] - wide["unit_1"]
    interactions["pair_interaction_0_2"] = wide["pair_0_2"] - wide["unit_0"] - wide["unit_2"]
    interactions["pair_interaction_1_2"] = wide["pair_1_2"] - wide["unit_1"] - wide["unit_2"]
    interactions["triple_minus_single_sum"] = wide["all_units"] - wide[SINGLE_GROUPS].sum(axis=1)
    # Third-order factorial contrast, controlling for all main and pairwise terms.
    interactions["pure_three_way_interaction"] = (
        wide["all_units"] - wide[PAIR_GROUPS].sum(axis=1) + wide[SINGLE_GROUPS].sum(axis=1)
    )

    subset_long = wide.melt(
        id_vars=index,
        value_vars=ALL_GROUPS,
        var_name="subset_intervention",
        value_name="effect",
    )
    subset_long["measure"] = measure
    subset_long["effect_type"] = subset_long["subset_intervention"].map(
        lambda g: "single" if g in SINGLE_GROUPS else "pair" if g in PAIR_GROUPS else "three_way"
    )
    return subset_long, interactions


def clustered_summary(data: pd.DataFrame, metrics: list[str], bootstrap: int, seed: int) -> pd.DataFrame:
    group_cols = [c for c in ("measure", "model", "lang", "level_id", "layer") if c in data]
    rng = np.random.default_rng(seed)
    rows = []
    for keys, group in data.groupby(group_cols, dropna=False, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        clusters = (group["seed"].astype(str) + ":" + group["item_id"].astype(str)).to_numpy()
        for metric in metrics:
            values = pd.to_numeric(group[metric], errors="coerce").to_numpy(dtype=float)
            valid = np.isfinite(values)
            vals = values[valid]
            cls = clusters[valid]
            if not len(vals):
                continue
            means_by_cluster = pd.Series(vals).groupby(cls).mean()
            point = float(means_by_cluster.mean())
            boot = np.empty(bootstrap, dtype=float)
            cluster_names = means_by_cluster.index.to_numpy()
            cluster_means = means_by_cluster.to_numpy(dtype=float)
            for b in range(bootstrap):
                sample_idx = rng.integers(0, len(cluster_names), size=len(cluster_names))
                boot[b] = float(cluster_means[sample_idx].mean())
            row = dict(zip(group_cols, keys))
            row.update(metric=metric, mean=point,
                       ci_low=float(np.quantile(boot, .025)), ci_high=float(np.quantile(boot, .975)),
                       n_prompt_pairs=int(len(vals)), n_clusters=int(len(cluster_names)))
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True,
                        help="The runner's runs/<run-id> directory")
    parser.add_argument("--output-dir", type=Path,
                        help="Defaults to the sibling evaluation/<run-id> directory")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    run_dir = args.run_dir.expanduser().resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(run_dir)
    out_dir = args.output_dir.expanduser().resolve() if args.output_dir else run_dir.parent.parent / "evaluation" / run_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)

    subset_tables = []
    interaction_tables = []
    for measure in ("denoising", "noising", "placebo"):
        raw = load_measure(run_dir, measure)
        subsets, interactions = make_item_effects(raw, measure)
        subset_tables.append(subsets)
        interaction_tables.append(interactions)

    subsets_all = pd.concat(subset_tables, ignore_index=True)
    interactions_all = pd.concat(interaction_tables, ignore_index=True)
    metric_cols = ["pair_interaction_0_1", "pair_interaction_0_2", "pair_interaction_1_2",
                   "triple_minus_single_sum", "pure_three_way_interaction"]
    summary = clustered_summary(interactions_all, metric_cols, args.bootstrap, args.seed)
    subsets_all.to_csv(out_dir / "fe_subset_patch_effects.csv", index=False)
    interactions_all.to_csv(out_dir / "fe_subset_interactions.csv", index=False)
    summary.to_csv(out_dir / "fe_subset_interaction_summary.csv", index=False)
    print(f"Wrote FE subset and interaction tables to {out_dir}")


if __name__ == "__main__":
    main()
