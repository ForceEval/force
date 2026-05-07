# FORCE

FORCE is a summarization and evaluation pipeline for long-form and dialogue summarization tasks. It generates summaries with an OpenAI-compatible model, evaluates them with a judge model, and can iteratively revise drafts until they meet strict quality thresholds.

The repository currently supports:

- `cnndm`
- `summeval`
- `dialsummeval`

It also includes result artifacts under `Results/` and a local DialSummEval file under `data/`.

## What The Project Does

FORCE has two primary modes:

1. Generation + evaluation
   It samples source documents from a dataset, generates a summary, evaluates that summary, and may retry with targeted feedback until the score converges or retries are exhausted.
2. Evaluation-only
   It skips generation and evaluates summaries that already exist inside a dataset such as `summeval` or `dialsummeval`.

At a high level, the pipeline:

1. Loads a dataset.
2. Samples `n` posts/examples with a fixed random seed.
3. Maps the dataset to a domain profile.
4. Builds a prompt from `src/summary/prompt/Basic Prompt.txt`.
5. Generates a summary with an OpenAI-compatible chat model.
6. Evaluates summary quality with a judge model.
7. Produces retry guidance when thresholds are not met.
8. Saves raw outputs, metadata, and analytical CSV tables.

## Repository Structure

```text
FORCE/
├── main.py
├── config.py
├── requirements.txt
├── data/
│   └── DialSummEval.jsonl
├── src/
│   ├── evaluation/
│   │   └── evaluation.py
│   └── summary/
│       ├── dataset_loader.py
│       ├── llm_handler.py
│       ├── output_handler.py
│       └── prompt/
│           └── Basic Prompt.txt
└── Results/
```

## Prerequisites

Before installing, make sure you have:

- Python 3.10 or newer recommended
- `pip`
- An OpenAI API key for generation and judge-based evaluation
- Internet access to download Hugging Face datasets for `cnndm` and `summeval`

Optional:

- An Anthropic API key only if you change the judge model in `config.py` to a Claude model
- A virtual environment tool such as `venv`

## Environment Variables

Generation and evaluation both rely on API credentials from environment variables.

Required in normal usage:

```bash
export OPENAI_API_KEY="your_openai_api_key"
```

Optional if you switch the judge model to Claude in `config.py`:

```bash
export ANTHROPIC_API_KEY="your_anthropic_api_key"
```

## Installation

### 1. Clone or open the repository

```bash
cd /path/to/FORCE
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

The current `requirements.txt` file is encoded as UTF-16 with CRLF line endings. Some environments will still read it correctly, but standard `pip install -r requirements.txt` may fail depending on platform and tooling.

Try this first:

```bash
pip install -r requirements.txt
```

If that fails because of encoding, convert it once and retry:

```bash
iconv -f UTF-16LE -t UTF-8 requirements.txt > requirements.utf8.txt
pip install -r requirements.utf8.txt
```

### 4. Export credentials

```bash
export OPENAI_API_KEY="your_openai_api_key"
```

## Core Dependencies

The project depends on a standard Python stack for LLM workflows and analytics, including:

- `openai`
- `langchain-openai`
- `langgraph`
- `datasets`
- `tiktoken`
- `jinja2`
- `pandas`
- `numpy`
- `scipy`
- `requests`

## Configuration

Most defaults live in `config.py`.

Important defaults:

- Generation API base URL: `https://api.openai.com/v1`
- Default generation context limit: `16384`
- Default prompt technique: `basic`
- Default judge model: `gpt-4o-mini`
- Default retry limit: `3`
- Default threshold target: `0.975`

Domain profiles currently defined:

- `news`
- `daily_life_casual`
- `generic`

Dataset-to-domain mappings currently used:

- `cnndm` -> `news`
- `summeval` -> `news`
- `dialsummeval` -> `daily_life_casual`

## Command-Line Usage

The CLI entrypoint is `main.py`.

### Required arguments

- `--num_posts`
- `--dataset`
- `--model` for generation mode

### Optional arguments

- `--seed`
- `--prompt_technique`
- `--temperature`
- `--max_tokens`
- `--reasoning`
- `--evaluate_only`
- `--domain`

### Supported dataset values

The current CLI allows:

- `cnndm`
- `summeval`
- `dialsummeval`

## Example Commands

### Run generation + evaluation on CNN/DailyMail

```bash
python main.py \
  --num_posts 5 \
  --dataset cnndm \
  --model gpt-4o-mini \
  --temperature 0.3 \
  --max_tokens 16384 \
  --seed 42
```

### Run generation + evaluation on DialSummEval

```bash
python main.py \
  --num_posts 10 \
  --dataset dialsummeval \
  --model gpt-4o-mini \
  --domain daily_life_casual
```

### Evaluate existing summaries from SummEval without generating new ones

```bash
python main.py \
  --num_posts 20 \
  --dataset summeval \
  --evaluate_only
```

### Evaluate existing summaries from DialSummEval

```bash
python main.py \
  --num_posts 20 \
  --dataset dialsummeval \
  --evaluate_only
```

### Use a reasoning-style model

If your model emits `<think>...</think>` blocks, enable:

```bash
python main.py \
  --num_posts 5 \
  --dataset cnndm \
  --model your-model-name \
  --reasoning
```

## Methodology

FORCE uses an iterative generate-judge-revise workflow.

### 1. Dataset loading and sampling

`DatasetLoader` normalizes different dataset schemas into a common structure:

- `source`
- `reference`
- optional `summary`
- optional `human_scores`
- optional `baseline_scores`

The pipeline samples examples randomly using a seeded RNG for reproducibility.

### 2. Domain-aware prompt construction

The system selects a domain profile and injects task framing into a Jinja2 prompt template. This lets the same pipeline behave differently for news-style summarization and dialogue summarization.

### 3. Dynamic context packing

Before generation, the pipeline estimates token budget with `tiktoken`, reserves space for output, and truncates or drops source segments to fit within the configured context window.

### 4. Summary generation

The generation model is called through `langchain_openai.ChatOpenAI` against an OpenAI-compatible API endpoint. The code requires `OPENAI_API_KEY` even if you later point `base_url` at another compatible provider.

### 5. Multi-dimensional evaluation

The evaluation stage uses a judge model and scores summaries on up to four dimensions:

- factual consistency
- relevance
- coherence
- fluency

In the current default config:

- factual consistency is enabled
- relevance is disabled
- coherence is disabled
- fluency is disabled

The composite `force_score` is the average of the enabled dimensions only.

### 6. Feedback-driven revision

If a summary misses thresholds, the evaluator creates targeted corrective feedback. That feedback is embedded into the next prompt as a strict revision directive, and the model tries again.

### 7. Early stopping

The retry loop stops when one of these conditions is met:

- all enabled checks pass
- max retries is reached
- score gets worse
- score improvement plateaus below the convergence threshold

## Evaluation Logic

The judge prompts in `src/evaluation/evaluation.py` are rubric-based and expect a `[RESULT]` score in the output. Scores are normalized from `0-100` into `0.0-1.0`.

Thresholds are defined in `config.py`:

- `min_factual_consistency = 0.975`
- `min_relevance = 0.975`
- `min_coherence = 0.975`
- `min_fluency = 0.975`
- `min_force_score = 0.975`

This is intentionally strict. If you want a more permissive setup, lower those values in `config.py`.

## Outputs

The pipeline writes outputs under `outputs/` by default.

Generated artifacts include:

- a raw per-run CSV
- a metadata text file
- analytical CSV tables derived from the run

Saved fields include:

- generated summary
- source text
- reference summary
- per-dimension scores
- feedback text
- token counts
- timing
- retry counts
- human annotation scores when available
- baseline metric scores when available

## Data Sources

The code currently loads data from:

- Hugging Face Hub for `cnndm`
- Hugging Face Hub for `summeval`
- local file `data/DialSummEval.jsonl` for `dialsummeval`

Because of that:

- `cnndm` and `summeval` need network access the first time they are loaded
- `dialsummeval` depends on the local JSONL file already present in `data/`

## Reproducibility Notes

To improve reproducibility:

- set `--seed`
- keep model, prompt, and thresholds fixed
- keep dataset and sample size fixed
- record the exact output metadata file

Be aware that remote LLM APIs can still introduce run-to-run variance even with a fixed seed, depending on provider behavior.

## Known Caveats

- Several docstrings and CLI help strings still mention Ollama, but the current implementation uses OpenAI-compatible APIs through `langchain_openai` and `openai`.
- `requirements.txt` is UTF-16 encoded, which may break naive `pip` workflows.
- The CLI currently restricts datasets to `cnndm`, `summeval`, and `dialsummeval`, even though `DatasetLoader` contains broader dataset handling logic.
- In default configuration, only factual consistency is actively scored unless you enable the other dimensions in `config.py`.
- The threshold defaults are extremely high and may produce multiple retries or frequent failures on weaker models.

## Troubleshooting

### `OPENAI_API_KEY environment variable is not set`

Set:

```bash
export OPENAI_API_KEY="your_openai_api_key"
```

### Dataset download fails

Check:

- internet connectivity
- Hugging Face availability
- whether the dataset name is supported by the CLI

### `pip install -r requirements.txt` fails

Convert the file from UTF-16 to UTF-8 first:

```bash
iconv -f UTF-16LE -t UTF-8 requirements.txt > requirements.utf8.txt
pip install -r requirements.utf8.txt
```

### Evaluation is stricter than expected

Inspect and adjust:

- judge model in `config.py`
- enabled dimensions in `config.py`
- threshold values in `config.py`
- retry settings in `config.py`

## Suggested Next Improvements

If you plan to maintain this repository, the highest-value follow-ups are:

1. Convert `requirements.txt` to UTF-8.
2. Update stale Ollama wording in help text and docstrings.
3. Add a `.env.example`.
4. Add a small smoke-test command and expected output.
5. Expose evaluation-dimension toggles through the CLI instead of hard-coding them in `config.py`.

## License

No license file is currently present in this repository. Add one explicitly if you intend to distribute or open-source the project.
