# Additional-language frame prediction

This folder runs the frame-prediction experiment for the three evaluated additional languages: 

- Modern Irish (`ga`),
- Latin (`la`),
- Swahili (`sw`).

Differently from the main experiment for the initial four languages (English, German, Chinese and Italian), where the fillers were included directly in the script, here the script `run_additional_language-experiment.py` reads the filler inventory from `fillers.csv`.

## Structure and content of the subfolder

- `fillers.csv`: source table, one row per FrameNet frame element; each language cell contains three semicolon-separated fillers.
- `fillers_long.csv`: the same inventory expanded into aligned filler variants.
- `run_additional_language_experiment.py`: it builds FE conditions from the CSV (with k=1,2,3), scores candidate frames with the same four HF language models, and writes per-example predictions, an accuracy summary, and a run manifest.

## How to run

Install the general requirements from the repository [root](https://github.com/lorenzoaugello/framenet-mechanistic). Authentication with Hugging Face is needed for Llama3.1:8B. Then run the full experiment for the three additional languages, four models, and four seeds:

```bash
python experiments/additional_languages/run_additional_language_experiment.py \
  --run-id added-languages-main \
  --models gemma-2-2b qwen2.5-7b mistral-7b llama-3.1-8b \
  --languages ga la sw
```

If you want to run a small pilot first, use `--models` and `--languages` to select a smaller run. Results will be saved under `experiments/additional_languages/outputs/<run-id>/`.

To run the same experiment with the multilingual model we use in the paper, please add its ID in the script: `"llamax3-8b": "LLaMAX/LLaMAX3-8B"`, and specify when running in the cli with `--models llamax3-8b`.

## Evaluation details

For each frame, the script enumerates all (3^3) combinations of the three fillers for its three frame elements. It evaluates every subset of one, two, or three elements, yielding 648, 648, and 216 prompts per language for (k=1,2,3), respectively. Duplicate fillers are preserved as supplied in the source table; consequently, repeated entries can produce repeated prompts and are counted with their original multiplicity.

The candidate outputs expected from the models will be the canonical FrameNet frame IDs from the CSV (for example, `Commerce_buy` and `Education_teaching`). As explained in the paper, the runner compares their first-token logits, matching the candidate-scoring approach used by the repository's main model runner.

N.B. Here, we measure frame-prediction accuracy only. We do not run activation patching, which is only explored for the first main four languages.

Everything will be recorded in `run_manifest.json`.
