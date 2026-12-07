#!/usr/bin/env python3
"""Preprocess, promote the existing multilingual stimuli to test, and run the full grid.

This driver expects 01_preprocess_frames.py and 02_run_and_evaluate.py beside it.
It uses the notebook's translated pilot examples as the confirmatory test set, as requested.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import pandas as pd

LANGS = ["en", "it", "de", "zh"]
MODELS = ["gemma-2-2b", "qwen2.5-7b", "mistral-7b", "llama-3.1-8b"]
PROMOTED_LEVELS = {"FE3", "MULTILINGUAL_FE3", "PRIOR_PHASE4"}
DATASET_VERSION = "dataset_v2_multilingual"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", default="frames_multilingual_output",
                   help="Shared root for preprocessed data, model outputs, and summaries.")
    p.add_argument("--dataset-version", default=DATASET_VERSION)
    p.add_argument("--run-id", default="confirmatory_all_" + time.strftime("%Y%m%d_%H%M%S"))
    p.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    p.add_argument("--languages", nargs="+", choices=LANGS, default=LANGS)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-patch-pairs", type=int, default=2)
    p.add_argument("--force-preprocess", action="store_true", help="Rebuild the tables even if a promoted dataset is already present.")
    p.add_argument("--resume", action="store_true", help="Resume this run ID from its saved behavior and patch progress.")
    p.add_argument("--preprocess-script", default="01_preprocess_frames.py")
    p.add_argument("--runner-script", default="02_run_and_evaluate_resume.py")
    return p.parse_args()


def resolve_script(value, script_dir):
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = script_dir / path
    if not path.is_file():
        raise FileNotFoundError(f"Required script not found: {path}")
    return path.resolve()


def main():
    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    preprocess = resolve_script(args.preprocess_script, script_dir)
    runner = resolve_script(args.runner_script, script_dir)
    root = Path(args.output_dir).expanduser().resolve()
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    examples_path = data_dir / f"component_examples_{args.dataset_version}.csv"
    manifest_path = data_dir / "confirmatory_split_override.json"
    required_tables = [
        data_dir / f"frames_{args.dataset_version}.csv",
        data_dir / f"component_levels_{args.dataset_version}.csv",
        examples_path,
        data_dir / f"frame_labels_{args.dataset_version}.csv",
    ]
    reuse_preprocessed = False
    if not args.force_preprocess and manifest_path.is_file() and all(p.is_file() for p in required_tables):
        try:
            existing_manifest = json.loads(manifest_path.read_text())
            reuse_preprocessed = existing_manifest.get("dataset_version") == args.dataset_version
        except (OSError, json.JSONDecodeError):
            reuse_preprocessed = False

    if reuse_preprocessed:
        print("Reusing preprocessed, confirmatory-labeled tables:", data_dir, flush=True)
        examples = pd.read_csv(examples_path)
        promoted_rows = int(existing_manifest.get("promoted_example_rows", 0))
    else:
        # Build the same versioned tables as the notebook, including its translations.
        preprocess_cmd = [sys.executable, str(preprocess), "--output-dir", str(root),
                          "--mode", "confirmatory", "--dataset-version", args.dataset_version]
        print("Preprocessing:", " ".join(preprocess_cmd), flush=True)
        subprocess.run(preprocess_cmd, check=True)
        if not examples_path.is_file():
            raise FileNotFoundError(f"Preprocessing did not create {examples_path}")

        # The notebook marks these translated inventory examples as pilot. Per the requested
        # protocol, relabel those existing scenarios as the confirmatory test split. Scenario
        # IDs remain shared across translations; no new translations or ratings are fabricated.
        examples = pd.read_csv(examples_path)
        promote = examples["level_id"].isin(PROMOTED_LEVELS) & examples["split"].eq("pilot")
        promoted_rows = int(promote.sum())
        examples.loc[promote, "split"] = "test"
        examples.to_csv(examples_path, index=False)

        override = {
            "mode": "confirmatory",
            "split": "test",
            "dataset_version": args.dataset_version,
            "promoted_levels": sorted(PROMOTED_LEVELS),
            "promoted_example_rows": promoted_rows,
            "ratings_required": False,
            "note": "Existing notebook pilot-labeled translated scenarios were assigned to test per user instruction.",
        }
        manifest_path.write_text(json.dumps(override, indent=2))

    selected = examples[examples["split"].eq("test") & examples["lang"].isin(args.languages)]
    counts = selected.groupby("lang").scenario_id.nunique().to_dict()
    missing = [lang for lang in args.languages if counts.get(lang, 0) == 0]
    if missing:
        raise RuntimeError(f"No promoted test scenarios for languages {missing}; stopping before model downloads.")

    if reuse_preprocessed:
        existing_manifest["test_scenarios_by_language"] = counts
        manifest = existing_manifest
    else:
        manifest = {
            "mode": "confirmatory",
            "split": "test",
            "dataset_version": args.dataset_version,
            "promoted_levels": sorted(PROMOTED_LEVELS),
            "promoted_example_rows": promoted_rows,
            "test_scenarios_by_language": counts,
            "ratings_required": False,
            "note": "Existing notebook pilot-labeled translated scenarios were assigned to test per user instruction.",
        }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print("Confirmatory split coverage:", counts, flush=True)

    run_cmd = [sys.executable, str(runner),
               "--output-dir", str(root),
               "--dataset-version", args.dataset_version,
               "--run-id", args.run_id,
               "--mode", "confirmatory",
               "--models", *args.models,
               "--languages", *args.languages,
               "--seeds", *map(str, args.seeds),
               "--batch-size", str(args.batch_size),
               "--max-patch-pairs", str(args.max_patch_pairs)]
    run_cmd.append("--resume")  # Always pass resume; fresh run IDs still start normally.
    print("Running model grid:", " ".join(run_cmd), flush=True)
    subprocess.run(run_cmd, check=True, env=os.environ.copy())
    print(f"Pipeline complete. Results: {root / 'runs' / args.run_id}", flush=True)


if __name__ == "__main__":
    main()
