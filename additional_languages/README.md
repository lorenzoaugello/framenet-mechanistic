# Additional-language frame prediction

This folder runs the frame-prediction experiment for Modern Irish (`ga`), Latin (`la`), and Swahili (`sw`). Yoruba is not included. It reads the filler inventory from [`fillers.csv`](fillers.csv); the runner does not rely on the incomplete external asset/generator chain in the originally supplied driver.

## Contents

- `fillers.csv`: source table, one row per FrameNet frame element; each language cell contains three semicolon-separated fillers.
- `fillers_long.csv`: the same inventory expanded into aligned filler variants.
- `prepare_fillers.py`: regenerates `fillers_long.csv` from `fillers.csv`.
- `run_additional_language_experiment.py`: builds (k=1,2,3) FE conditions from the CSV, scores candidate frames with Hugging Face causal language models, and writes per-example predictions, an accuracy summary, and a run manifest.

## Run

Install the repository requirements from the repository root and authenticate with Hugging Face if the selected model requires access. Then run, for example:

```bash
python experiments/additional_languages/run_additional_language_experiment.py \
  --run-id added-languages-main \
  --models gemma-2-2b qwen2.5-7b mistral-7b llama-3.1-8b \
  --languages ga la sw
```

Use `--models` and `--languages` to select a smaller run. Only `ga`, `la`, and `sw` are accepted. Set `HF_TOKEN` in the environment for gated models. Results are saved under `experiments/additional_languages/outputs/<run-id>/`.

## Evaluation details

For each frame, the script enumerates all (3^3) combinations of the three fillers for its three frame elements. It evaluates every subset of one, two, or three elements, yielding 648, 648, and 216 prompts per language for (k=1,2,3), respectively. Duplicate fillers are preserved as supplied in the source table; consequently, repeated entries can produce repeated prompts and are counted with their original multiplicity.

The prompt instruction is in English, with participant fillers in the selected language. Candidate outputs are the canonical FrameNet frame IDs from the CSV (for example, `Commerce_buy` and `Education_teaching`). The runner compares their first-token logits, matching the candidate-scoring approach used by the repository's main model runner. This gives a common output inventory across languages; it does not use translated frame labels or few-shot demonstrations. The supplied filler table does not contain those translations or demonstrations.

The additional-language run measures frame-prediction accuracy only. It does not run activation patching. Model identifiers and revisions, input-file hash, scoring setup, data type, and example counts are recorded in `run_manifest.json`.
