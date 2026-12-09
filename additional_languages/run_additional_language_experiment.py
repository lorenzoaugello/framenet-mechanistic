#!/usr/bin/env python3
"""Run frame prediction from the additional-language filler CSV.

Each source row contains three aligned fillers for one frame element. The runner
enumerates the 3^3 filler combinations for each frame and evaluates all FE subsets
of sizes k=1, 2, and 3. Scoring follows the repository's next-token candidate
scoring approach.
"""

import argparse
import hashlib
import json
import os
import time
from collections import defaultdict
from itertools import combinations, product
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


HERE = Path(__file__).resolve().parent
LANG_COLUMNS = {"ga": "modern_irish", "la": "latin", "sw": "swahili"}
MODEL_IDS = {
    "gemma-2-2b": "google/gemma-2-2b",
    "llama-3.1-8b": "meta-llama/Llama-3.1-8B",
    "mistral-7b": "mistralai/Mistral-7B-v0.3",
    "qwen2.5-7b": "Qwen/Qwen2.5-7B",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fillers-csv", type=Path, default=HERE / "fillers.csv")
    parser.add_argument("--output-dir", type=Path, default=HERE / "outputs")
    parser.add_argument("--run-id", default="additional_languages_" + time.strftime("%Y%m%d_%H%M%S"))
    parser.add_argument("--languages", nargs="+", choices=sorted(LANG_COLUMNS), default=["ga", "la", "sw"])
    parser.add_argument("--models", nargs="+", choices=sorted(MODEL_IDS), default=list(MODEL_IDS))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dtype", choices=["auto", "bfloat16", "float16", "float32"], default="auto")
    parser.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"))
    return parser.parse_args()


def load_fillers(path: Path):
    df = pd.read_csv(path, encoding="utf-8-sig")
    required = {"frame", "frame_element", "english", "swahili", "modern_irish", "latin"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Filler CSV is missing columns: {sorted(missing)}")
    if df.duplicated(["frame", "frame_element"]).any():
        raise ValueError("Each frame/frame-element pair must occur exactly once.")

    lexicon = defaultdict(list)
    for row in df.to_dict("records"):
        for lang, column in LANG_COLUMNS.items():
            variants = [value.strip() for value in str(row[column]).split(";")]
            if len(variants) != 3 or any(not value for value in variants):
                raise ValueError(f"Expected three nonempty {lang} variants for {row['frame']}/{row['frame_element']}.")
            lexicon[row["frame"]].append({"frame_element": row["frame_element"], "variants": variants})

    if len(lexicon) != 8:
        raise ValueError(f"Expected 8 frames, found {len(lexicon)}.")
    for frame, elements in lexicon.items():
        if len(elements) != 3:
            raise ValueError(f"Expected 3 frame elements for {frame}, found {len(elements)}.")
    return lexicon


def build_conditions(lexicon, lang):
    """Return condition records, preserving duplicate fillers from the source table."""
    records = []
    frame_ids = list(lexicon)
    for frame, elements in lexicon.items():
        variants = [element["variants"] for element in elements]
        for scenario_idx, choices in enumerate(product(range(3), repeat=3), start=1):
            cue_values = [variants[i][choices[i]] for i in range(3)]
            for k in (1, 2, 3):
                for subset in combinations(range(3), k):
                    selected = [cue_values[i] for i in subset]
                    prompt = (
                        "Participants: " + "; ".join(selected) + "\n"
                        "Choose the FrameNet frame that best fits these participants.\n"
                        "Candidate frame IDs: " + ", ".join(frame_ids) + "\n"
                        "Return only one candidate frame ID.\nFrame ID: "
                    )
                    records.append({
                        "example_id": f"{lang}:{frame}:{scenario_idx}:k{k}:fe{'-'.join(str(i + 1) for i in subset)}",
                        "lang": lang,
                        "frame": frame,
                        "scenario": scenario_idx,
                        "k": k,
                        "frame_elements": "|".join(elements[i]["frame_element"] for i in subset),
                        "participants": "|".join(selected),
                        "prompt": prompt,
                    })
    return pd.DataFrame.from_records(records)


def choose_dtype(name, device):
    if name == "float32":
        return torch.float32
    if name == "float16":
        if device == "cpu":
            raise ValueError("float16 is not enabled for CPU runs; use --dtype float32 or auto.")
        return torch.float16
    if name == "bfloat16":
        if device == "cpu" or not torch.cuda.is_bf16_supported():
            raise ValueError("bfloat16 requires a CUDA device that supports it; use --dtype auto.")
        return torch.bfloat16
    if device == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16 if device == "cuda" else torch.float32


def get_candidate_ids(tokenizer, prompt, frame_ids):
    prompt_ids = tokenizer(prompt, add_special_tokens=True)["input_ids"]
    candidate_ids = {}
    for label in frame_ids:
        full_ids = tokenizer(prompt + label, add_special_tokens=True)["input_ids"]
        if full_ids[:len(prompt_ids)] != prompt_ids:
            raise ValueError(f"Tokenizer boundary mismatch for candidate label {label!r}.")
        if len(full_ids) <= len(prompt_ids):
            raise ValueError(f"Empty candidate continuation for {label!r}.")
        candidate_ids[label] = full_ids[len(prompt_ids)]
    ids = list(candidate_ids.values())
    if len(set(ids)) != len(ids):
        raise ValueError("Candidate frame IDs collide at the first token for this tokenizer.")
    return candidate_ids


@torch.inference_mode()
def score_model(model, tokenizer, conditions, frame_ids, batch_size):
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    candidate_ids = get_candidate_ids(tokenizer, conditions.iloc[0].prompt, frame_ids)
    candidate_token_ids = torch.tensor([candidate_ids[label] for label in frame_ids])
    device = model.get_input_embeddings().weight.device
    candidate_token_ids = candidate_token_ids.to(device)

    outputs = []
    for start in range(0, len(conditions), batch_size):
        batch = conditions.iloc[start:start + batch_size]
        encoded = tokenizer(batch.prompt.tolist(), padding=True, return_tensors="pt")
        encoded = {key: value.to(device) for key, value in encoded.items()}
        logits = model(**encoded, use_cache=False).logits[:, -1, :].float()
        candidate_scores = logits.index_select(1, candidate_token_ids)
        indices = candidate_scores.argmax(dim=1).cpu().tolist()
        for idx, (_, row) in zip(indices, batch.iterrows()):
            prediction = frame_ids[idx]
            outputs.append({
                "example_id": row.example_id,
                "lang": row.lang,
                "frame": row.frame,
                "scenario": row.scenario,
                "k": row.k,
                "frame_elements": row.frame_elements,
                "participants": row.participants,
                "prediction": prediction,
                "correct": int(prediction == row.frame),
            })
    return pd.DataFrame(outputs)


def main():
    args = parse_args()
    filler_path = args.fillers_csv.expanduser().resolve()
    lexicon = load_fillers(filler_path)
    frame_ids = list(lexicon)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = choose_dtype(args.dtype, device)
    run_dir = args.output_dir.expanduser().resolve() / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    all_summaries = []
    for model_key in args.models:
        model_id = MODEL_IDS[model_key]
        print(f"Loading {model_key} ({model_id}) on {device} with {dtype}.", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True, token=args.hf_token)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model_kwargs = {"torch_dtype": dtype, "token": args.hf_token}
        if device == "cuda":
            model_kwargs["device_map"] = "auto"
        model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs).eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)

        for lang in args.languages:
            conditions = build_conditions(lexicon, lang)
            predictions = score_model(model, tokenizer, conditions, frame_ids, args.batch_size)
            predictions.insert(0, "model", model_key)
            predictions.to_csv(run_dir / f"predictions_{model_key}_{lang}.csv", index=False)
            summary = (predictions.groupby(["model", "lang", "k"], as_index=False)
                       .agg(accuracy=("correct", "mean"), n=("correct", "size")))
            all_summaries.append(summary)
            print(summary.to_string(index=False), flush=True)
        del model, tokenizer
        if device == "cuda":
            torch.cuda.empty_cache()

    summary_df = pd.concat(all_summaries, ignore_index=True)
    summary_df.to_csv(run_dir / "accuracy_by_model_language_k.csv", index=False)
    file_hash = hashlib.sha256(filler_path.read_bytes()).hexdigest()
    manifest = {
        "run_id": args.run_id,
        "filler_csv": str(filler_path),
        "filler_csv_sha256": file_hash,
        "languages": args.languages,
        "models": {key: MODEL_IDS[key] for key in args.models},
        "frame_ids": frame_ids,
        "k_values": [1, 2, 3],
        "examples_per_language_and_k": {
            str(k): len(build_conditions(lexicon, args.languages[0]).query("k == @k"))
            for k in (1, 2, 3)
        },
        "scoring": "argmax next-token logit over first token of canonical FrameNet frame IDs",
        "prompt_language": "English instruction; participant fillers in selected language",
        "device": device,
        "dtype": str(dtype),
        "torch_version": torch.__version__,
        "translation_duplicates_preserved": True,
    }
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved results to {run_dir}", flush=True)


if __name__ == "__main__":
    main()
