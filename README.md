# RepoReviewer Benchmark

A lightweight benchmark environment for evaluating LLM agents on pull request review tasks.

This project simulates code review workflows where an agent must:
- run CI-style checks,
- inspect diffs,
- detect issues (style, secrets, logic bugs),
- and choose a final PR decision.

## Project Structure

- `baseline.py` - benchmark runner and universal LLM client (OpenAI, Gemini, Anthropic, Ollama, custom OpenAI-compatible endpoints)
- `env.py` - simulation environment (`RepoReviewerEnv`)
- `models.py` - Pydantic schemas for observations, actions, and PR data
- `openenv.yaml` - OpenENV metadata and entrypoint definition
- `tasks/` - benchmark tasks:
  - `easy_style.json`
  - `medium_secret.json`
  - `hard_logic.json`

## Requirements

- Python 3.10+
- One of the following model providers:
  - OpenAI (`OPENAI_API_KEY`)
  - Anthropic (`ANTHROPIC_API_KEY`)
  - Gemini (`GEMINI_API_KEY`)
  - Ollama running locally

Install dependencies:

```bash
pip install -r requirements.txt
```

## Quick Start

Run with auto-detection (recommended):

```bash
python baseline.py
```

Auto-detection order:
1. OpenAI key
2. Anthropic key (if `anthropic` package is installed)
3. Gemini key
4. Local Ollama fallback

Run with explicit provider/model:

```bash
python baseline.py --provider openai --model gpt-4o --key YOUR_API_KEY
```

Examples:

```bash
python baseline.py --provider gemini --model gemini-2.5-flash --key YOUR_GEMINI_API_KEY
python baseline.py --provider anthropic --model claude-3-5-sonnet-20241022 --key YOUR_ANTHROPIC_API_KEY
python baseline.py --provider ollama --model llama3
```

## Docker

Build image:

```bash
docker build -t reporeviewer .
```

Run container:

```bash
docker run --rm reporeviewer
```

To pass API keys:

```bash
docker run --rm -e OPENAI_API_KEY=YOUR_KEY reporeviewer
```

## Benchmark Output

For each task, the runner prints:
- selected actions per step,
- per-step reward,
- evaluation result,
- and final cumulative score.

At the end, it prints a total benchmark score across all tasks.

## Notes

- `request_changes` actions are expected to include both `line_number` and `comment`.
- `reject_pr` actions are expected to include a `comment`.
- `view_diff` actions are expected to include `target_file`.

These constraints are part of the evaluation protocol in `baseline.py`.
