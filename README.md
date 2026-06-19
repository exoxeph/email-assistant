# Email Generation Assistant

This project compares two strategies for generating professional emails from
three user inputs:

- `intent`: what the email should accomplish
- `key_facts`: factual points that should shape the message
- `tone`: the desired writing style

The repository contains both approaches, a Streamlit demo UI, shared evaluation
metrics, and the final raw evaluation output.

## Approaches

### Model A: Baseline Prompt

Model A is a single-prompt baseline. It sends the raw user inputs directly to
the LLM and asks it to write the final email in one step.

Characteristics:

- no preprocessing
- no contradiction detection
- no ambiguity gate
- no relevance filtering before generation

Code:

- [model_a_approach/generator.py](model_a_approach/generator.py)
- [model_a_approach/prompts.py](model_a_approach/prompts.py)

### Model B: Advanced Pipeline

Model B is a two-stage pipeline:

1. An **Input Checker** normalizes intent, filters facts, preserves
   uncertainty, excludes instruction-like or irrelevant bullets, and decides
   whether the system should ask for clarification.
2. An **Email Generator** writes the final email only from the cleaned input.

Characteristics:

- intent normalization
- contradiction detection
- clarification routing
- fact filtering before generation

Code:

- [model_b_approach/pipeline.py](model_b_approach/pipeline.py)
- [model_b_approach/input_checker.py](model_b_approach/input_checker.py)
- [model_b_approach/email_generator.py](model_b_approach/email_generator.py)
- [model_b_approach/prompts.py](model_b_approach/prompts.py)

## Shared Components

- [src/llm_client.py](src/llm_client.py): provider wrapper for LLM calls
- [src/metrics.py](src/metrics.py): evaluation metrics and scoring logic
- [src/prompts.py](src/prompts.py): shared judge prompts used during evaluation
- [src/schemas.py](src/schemas.py): shared request/result schemas
- [src/bullet_input.py](src/bullet_input.py): Streamlit bullet-list widget
- [app.py](app.py): Streamlit UI for the advanced pipeline
- [evaluate.py](evaluate.py): evaluation runner comparing Model A vs Model B

## Custom Metrics

The evaluation uses three custom metrics:

1. **Intent and Fact Fidelity**
2. **Ambiguity and Clarification Handling**
3. **Email Quality and Delivery Readiness**

Metric definitions are documented in
[evaluation_metrics.md](evaluation_metrics.md).

## Setup

### Requirements

- Python 3.11+
- Poetry
- at least one configured LLM backend

### Install

```bash
poetry install
```

### Configure environment

Copy `.env.example` to `.env` and fill in the provider settings you want to
use.

Supported backends in [src/llm_client.py](src/llm_client.py):

- `gemini`
- `nvidia`

Example:

```bash
cp .env.example .env
```

Important environment variables:

- `LLM_PROVIDER`
- `GEMINI_API_KEY`
- `GEMINI_MODEL`
- `NVIDIA_API_KEY`
- `NVIDIA_MODEL`

## Run the App

To launch the Streamlit demo:

```bash
poetry run streamlit run app.py
```

The UI uses **Model B** by default because it is the production-oriented
pipeline.

## Run the Evaluation

To evaluate both strategies on the scenario set:

```bash
poetry run python evaluate.py --strategy both --output data/evaluation_results.json
```

Useful variants:

```bash
poetry run python evaluate.py --limit 3 --strategy both
poetry run python evaluate.py --strategy baseline
poetry run python evaluate.py --strategy advanced
```

## Final Evaluation Output

The final raw evaluation artifact is:

- [data/evaluation_results.json](data/evaluation_results.json)

The scenario set is:

- [data/test_scenarios.json](data/test_scenarios.json)

## Repository Structure

```text
app.py
evaluate.py
model_a_approach/
  generator.py
  prompts.py
model_b_approach/
  pipeline.py
  input_checker.py
  email_generator.py
  prompts.py
src/
  bullet_input.py
  llm_client.py
  metrics.py
  prompts.py
  schemas.py
data/
  evaluation_results.json
  test_scenarios.json
```

## Recommended Production Strategy

Based on the final evaluation results, **Model B (advanced pipeline)** is the
recommended production strategy because it performed better on all three custom
metrics and was more reliable on ambiguity-sensitive scenarios.
