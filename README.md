# Frame Prediction and Decomposition for Mechanistic Interpretability of Language Models

This repository includes the code and multilingual annotation resources for the paper *Frame Prediction and Decomposition for Mechanistic Interpretability of Language Models*.

First, we give an overview of how the repository is structured, divided into a resource subfolder and a scripts subfolder. 

The `resource` one includes the manual human annotations for the following languages:
- German;
- Italian;
- Simple Chinese.
  
They are all obtained first using online bilingual dictionaries with English as reference language, and then validated with two annotators per language. The annotation agreement scores are presented in the paper, as well as the details and guidelines for the annotation procedure.

Also, we report the frame elements translated in 
- Modern Irish;
- Latin;
- Swahili.

For detailed lexical fillers translations, the subfolder named `additional_languages` is provided, where all the fillers (three per each frame element, per each language) are reported. There, instructions on how to run the experiments for the additional languages are provided as well.

Once obtained, validated and aligned, all the translations were included in the data preprocessing and running scripts. For development reasons, the scripts for the main experiment do not read the annotatiopns from an external file, but they include the list of translations themselves.

The `scripts` subfolder contains the scripts to reproduce the experiments for the main languages. They are numbered from 1 to 5 and they are divided: first, we experiment with the four initial languages (English, German, Italian and Chinese) and four initial models (see below for a list of the models used); and second we test the models on additional three low-resourced languages (Latin, Modern Irish and Swahili), and we test an additional multilingual model. To run the experiment for the additional languages, please reference the script `02_run_and_evaluate_additional_languages.py`.

As explained in the paper, the activation patching experiments are performed only with the initial four languages (see the Methodology section for reference).

The `additional_languages` subfolder provides details on how to run experiments for Modern irish, Latin and Swahili.

## Repository layout

```text
.
├── resources/
│   └── cross_lingual_framenet/
│       ├── README.md
│       ├── ga_la_sw/frame_labels_ga_la_sw.csv
│       ├── german/german_annotations.csv
│       ├── italian/italian_annotations.csv
│       └── chinese/chinese_annotations.csv
├── scripts/
│   ├── 01_preprocess_frames.py
│   ├── 02_run_and_evaluate_resume.py
│   ├── 03_run_confirmatory_pipeline_resume.py
│   ├── 04_run_fe_subset_patch_experiment.py
│   └── 05_analyze_fe_subset_interactions.py
├── additional_languages/
│   ├── README.md
│   ├── fillers.csv
│   ├── fillers_long.csv
│   └── run_additional_language_experiment.py

├── outputs/                 # generated runs; ignored by Git
├── requirements.txt
└── .gitignore
```

The scripts are numbered in execution order. Script 05 is the post-processing step for the factorial interventions in script 04. This is run only for the four initial languages.

The following are the tested models. The same links are provided in the paper.
- [Gemma-2-2B](https://huggingface.co/google/gemma-2-2b)
- [Llama-3.1-8B](https://huggingface.co/meta-llama/Llama-3.1-8B),
- [Mistral-7B](https://huggingface.co/mistralai/Mistral-7B-v0.3)
- [Qwen2.5-7B](https://huggingface.co/Qwen/Qwen2.5-7B)
- [LLaMAX-3-8B](https://huggingface.co/LLaMAX/LLaMAX3-8B)



## Scope and reproducibility notes to keep in mind before running

- The script 02_run_and_evaluate_resume.py in `scripts` implements the four primary languages: English (`en`), German (`de`), Italian (`it`), and Chinese (`zh`). For implementing the experiments for the three additional languages (Modern Irish, Swahili and Latin), please consult the correspondent dedicated subfolder.
- The script 02_run_and_evaluate_resume.py only lists the four initially tested models. For running withmultilingual LlamaX, just change the model name and path in the script with the following: `"llamax3-8b": "LLaMAX/LLaMAX3-8B"`. Otherwise, specify
  ```bash
  --models llamax3-8b
  ```
  and a new run ID from your cli when running the command
  ```bash
  python scripts/02_run_and_evaluate_resume.py
  ```
- The confirmatory driver assigns the existing translated inventory examples to the `test` split and then runs the requested model grid. This split procedure is described in the driver and its `confirmatory_split_override.json` output; it does not create new translations or annotation ratings.
- No model weights or derived experiment outputs are included. Outputs are written beneath the selected `--output-dir`, with model revision and run metadata saved in each run directory. Hugging Face model revisions can change; retain the generated `run_info.json` files with any reported results. For the results and the outputs, we redirect to the Results section in the paper.
- The FrameNet preprocessing step uses NLTK's `framenet_v17` corpus, with documentation available [here](https://www.nltk.org/howto/framenet.html). NLTK downloads it automatically if it is not already available. Berkeley FrameNet and Hugging Face model access are subject to their respective terms. Llama 3.1 requires an approved Hugging Face account and license acceptance.

**N.B.** The paper is not published.

## Environment setup

Use Python 3.10 or later. Install a PyTorch build suitable for the machine's CUDA/CPU setup, then install the remaining dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For gated Hugging Face repositories, authenticate before running the models. For example:

```bash
huggingface-cli login
```

Alternatively, export `HF_TOKEN` in the shell. We remind that it is important not to commit access tokens. The scripts use CUDA when PyTorch detects it and otherwise use CPU; CPU runs may be substantially slower for these models. Reduce `--batch-size` if GPU memory is insufficient. We ran our experiments using an external GPU.

## Run the experiments

Run commands from the repository root. Start with one model, language, and seed to check the local setup before launching the full grid.

### 1. Pilot preprocessing and run

N.B. This is just to run an initial pilor experiment with one model, one language, and one seed. These are customizable in the command below.

Preprocessing builds the FrameNet-derived tables and prompt examples under `outputs/pilot/data/`:

```bash
python scripts/01_preprocess_frames.py \
  --output-dir outputs/pilot \
  --mode pilot
```

Score prompts and run the matched-prompt patching experiment for a small pilot:

```bash
python scripts/02_run_and_evaluate_resume.py \
  --output-dir outputs/pilot \
  --mode pilot \
  --run-id pilot-gemma-en \
  --models gemma-2-2b \
  --languages en \
  --seeds 0
```

The runner writes raw per-run behavior and patch files under `outputs/pilot/runs/<run-id>/` and aggregate tables under `outputs/pilot/evaluation/<run-id>/`. Use `--resume` to continue an interrupted run with the same run ID. Choose a new run ID when changing inputs or configuration.

### 2. Confirmatory experiment

The confirmatory driver preprocesses the dataset if necessary, promotes the designated multilingual examples to the `test` split, and launches the model grid. A single-model run is:

```bash
python scripts/03_run_confirmatory_pipeline_resume.py \
  --output-dir outputs/confirmatory \
  --run-id confirmatory-gemma-en \
  --models gemma-2-2b \
  --languages en \
  --seeds 0
```

To run the four primary models across all four primary languages and five seeds, use:

```bash
python scripts/03_run_confirmatory_pipeline_resume.py \
  --output-dir outputs/confirmatory \
  --run-id confirmatory-main \
  --models gemma-2-2b qwen2.5-7b mistral-7b llama-3.1-8b \
  --languages en de it zh \
  --seeds 0 1 2 3 4
```

Use `--resume` to continue that run ID after interruption. The model grid can require substantial GPU memory, storage, and runtime.

### 3. Factorial FE-subset interventions

Run script 04 against the same `outputs/confirmatory` data after the confirmatory driver has generated its tables. For a small run:

```bash
python scripts/04_run_fe_subset_patch_experiment.py \
  --output-dir outputs/confirmatory \
  --mode confirmatory \
  --run-id fe-factorial-gemma-en \
  --models gemma-2-2b \
  --languages en \
  --seeds 0
```

Then compute subset effects and clustered interaction summaries with script 05:

```bash
python scripts/05_analyze_fe_subset_interactions.py \
  --run-dir outputs/confirmatory/runs/fe-factorial-gemma-en
```

The analysis outputs are written to the corresponding `outputs/confirmatory/evaluation/<run-id>/` directory by default. The `--bootstrap` and `--seed` options control the clustered bootstrap summary.

## Outputs and provenance

Generated data tables are stored under `<output-dir>/data/`; raw runs under `<output-dir>/runs/<run-id>/`; and summaries under `<output-dir>/evaluation/<run-id>/`. The scripts record model IDs, resolved model revisions where available, tokenizer/model metadata, input hashes, seeds, device, and dtype.

We intentionally exclude the overall final outputs from Git, while they can be accessed in the paper.

## References

For a complete list of references used for our experiments and theoretical motivation, please review the dedicated section in the paper.
Here, we only cite the foundation FrameNet paper:

Collin F. Baker, Charles J. Fillmore, and John B. Lowe. 1998. [The Berkeley FrameNet Project](https://doi.org/10.3115/980845.980860). In Proceedings of the 36th Annual Meeting of the Association for Computational Linguistics and 17th International Conference on Computational Linguistics - Volume 1 (ACL '98/COLING '98), Vol. 1. Association for Computational Linguistics, USA, 86–90. 

