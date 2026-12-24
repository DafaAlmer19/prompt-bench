# prompt-bench

Zero-dependency Python CLI tool for batch-evaluating prompts against OpenAI-compatible LLM APIs (Groq, OpenRouter, OpenAI, or local Ollama). Measures latency, output length, token usage, and expected keyword coverage, then exports a structured Markdown report and optional JSON log.

## Features

- **Batch CSV / TSV / JSON Input:** Load structured prompt sets with optional `system` prompts, categories, and expected keywords.
- **OpenAI-Compatible API Support:** Configured for Groq by default (`https://api.groq.com/openai/v1/chat/completions`), easily pointed to any compatible endpoint via `--base-url` and `--model`.
- **Built-In `.env` Loader:** Reads `GROQ_API_KEY`, `LLM_API_KEY`, or `OPENAI_API_KEY` from `.env` or environment variables without third-party dependencies.
- **Automated Metrics & Checks:** Records response latency (ms), word/character counts, token usage, retry handling on HTTP 429/5xx, and keyword rubric checks (`PASS` / `PARTIAL` / `ERROR`).
- **Offline Mock Mode:** Test the full evaluation and report pipeline immediately with `--mock` without needing an API key.
- **Standard Library Only:** Runs on Python 3.8+ with zero external packages.

## Quick Start

1. Try it immediately in offline mock mode using the included sample dataset:

```bash
python prompt_bench.py sample_prompts.csv --mock --output eval_report.md
```

2. Run against the Groq API by creating a `.env` file in the project folder:

```env
GROQ_API_KEY=your_api_key_here
LLM_MODEL=llama-3.1-8b-instant
```

Then run:

```bash
python prompt_bench.py sample_prompts.csv --output eval_report.md --json-out eval_results.json --delay 0.5
```

3. Use a different OpenAI-compatible endpoint (e.g., local Ollama):

```bash
python prompt_bench.py sample_prompts.csv   --base-url http://localhost:11434/v1/chat/completions   --model llama3.2   --output ollama_report.md
```

## Input Format (CSV)

| Column | Required | Description |
| --- | --- | --- |
| `id` | No | Unique case ID (auto-numbered as `P01`, `P02` if omitted) |
| `category` | No | Grouping label such as `coding`, `summarization`, `qa` |
| `system` | No | Optional system instruction for the prompt |
| `prompt` | Yes | User prompt sent to the model |
| `expected_keywords` | No | Pipe (`|`) or comma-separated keywords checked against the output |

## Running Tests

```bash
python -m unittest test_prompt_bench.py -v
```
