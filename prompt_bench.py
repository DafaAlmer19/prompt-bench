#!/usr/bin/env python3
"""
prompt-bench: Zero-dependency Python CLI for batch-evaluating LLM prompts
against OpenAI-compatible APIs (Groq, OpenRouter, OpenAI, local Ollama),
tracking latency, length/token metrics, keyword checks, and generating Markdown reports.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

DEFAULT_BASE_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "llama-3.1-8b-instant"


@dataclass
class PromptCase:
    case_id: str
    prompt: str
    category: str = "general"
    system: str = ""
    expected_keywords: List[str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.expected_keywords is None:
            self.expected_keywords = []


@dataclass
class EvalResult:
    case_id: str
    category: str
    prompt: str
    model: str
    status: str
    latency_ms: int
    words: int
    chars: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    keyword_hits: int
    keyword_total: int
    missing_keywords: List[str]
    response: str
    error: str = ""


def load_dotenv(env_path: Path) -> Dict[str, str]:
    """Minimal .env parser using only the standard library."""
    loaded: Dict[str, str] = {}
    if not env_path.exists() or not env_path.is_file():
        return loaded

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key:
            loaded[key] = value
            os.environ.setdefault(key, value)
    return loaded


def parse_keywords(raw: Any) -> List[str]:
    if not raw:
        return []
    if isinstance(raw, list):
        return [str(k).strip() for k in raw if str(k).strip()]
    text = str(raw).strip()
    if not text:
        return []
    sep = "|" if "|" in text else ","
    return [part.strip() for part in text.split(sep) if part.strip()]


def load_prompts(path: Path) -> List[PromptCase]:
    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {path}")

    suffix = path.suffix.lower()
    cases: List[PromptCase] = []

    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError("JSON prompt file must contain a list of objects.")
        for idx, item in enumerate(data, start=1):
            if not isinstance(item, dict) or not str(item.get("prompt", "")).strip():
                continue
            cases.append(
                PromptCase(
                    case_id=str(item.get("id") or f"P{idx:02d}").strip(),
                    category=str(item.get("category") or "general").strip(),
                    system=str(item.get("system") or "").strip(),
                    prompt=str(item["prompt"]).strip(),
                    expected_keywords=parse_keywords(item.get("expected_keywords")),
                )
            )
    elif suffix in (".csv", ".tsv"):
        delimiter = "\t" if suffix == ".tsv" else ","
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh, delimiter=delimiter)
            for idx, row in enumerate(reader, start=1):
                prompt_text = (row.get("prompt") or "").strip()
                if not prompt_text:
                    continue
                cases.append(
                    PromptCase(
                        case_id=(row.get("id") or f"P{idx:02d}").strip(),
                        category=(row.get("category") or "general").strip(),
                        system=(row.get("system") or "").strip(),
                        prompt=prompt_text,
                        expected_keywords=parse_keywords(row.get("expected_keywords")),
                    )
                )
    else:
        raise ValueError(f"Unsupported input format '{suffix}'. Use .csv, .tsv, or .json.")

    if not cases:
        raise ValueError("No valid prompt rows found in input file.")
    return cases


def estimate_tokens(text: str) -> int:
    trimmed = text.strip()
    if not trimmed:
        return 0
    words = len(trimmed.split())
    return max(1, round((len(trimmed) / 4 + words * 1.3) / 2))


def evaluate_keywords(response_text: str, expected: List[str]) -> Tuple[int, List[str]]:
    if not expected:
        return 0, []
    lower_resp = response_text.lower()
    missing = [kw for kw in expected if kw.lower() not in lower_resp]
    hits = len(expected) - len(missing)
    return hits, missing


def call_chat_api(
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    system_prompt: str = "",
    temperature: float = 0.2,
    max_tokens: int = 512,
    timeout: int = 30,
    max_retries: int = 2,
) -> Dict[str, Any]:
    messages: List[Dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
    ).encode("utf-8")

    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "prompt-bench/1.0",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    last_error: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(base_url, data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw_body = resp.read().decode("utf-8")
                return json.loads(raw_body)
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            last_error = RuntimeError(f"HTTP {exc.code}: {err_body[:240]}")
            if exc.code in (429, 500, 502, 503, 504) and attempt < max_retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise last_error from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            last_error = RuntimeError(f"Network error: {exc}")
            if attempt < max_retries:
                time.sleep(1.0 * (attempt + 1))
                continue
            raise last_error from exc

    raise RuntimeError(str(last_error or "Unknown API error"))


def mock_chat_api(
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    system_prompt: str = "",
    **_kwargs: Any,
) -> Dict[str, Any]:
    _ = (base_url, api_key)
    """Deterministic offline responder for testing reports without an API key."""
    time.sleep(0.02)
    preview = prompt.strip().replace("\n", " ")[:120]
    reply = (
        f"[Mock {model}] Evaluated request: \"{preview}\". "
        "Key technical points covered: input validation, error handling, latency tracking, "
        "Python standard library usage, and structured JSON/Markdown output."
    )
    prompt_toks = estimate_tokens(system_prompt + " " + prompt)
    comp_toks = estimate_tokens(reply)
    return {
        "choices": [{"message": {"role": "assistant", "content": reply}}],
        "usage": {
            "prompt_tokens": prompt_toks,
            "completion_tokens": comp_toks,
            "total_tokens": prompt_toks + comp_toks,
        },
    }


def extract_response_text(data: Dict[str, Any]) -> str:
    choices = data.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    return str(msg.get("content") or "").strip()


def run_evaluation(
    cases: List[PromptCase],
    model: str,
    base_url: str,
    api_key: str,
    temperature: float = 0.2,
    max_tokens: int = 512,
    timeout: int = 30,
    delay: float = 0.0,
    caller: Optional[Callable[..., Dict[str, Any]]] = None,
) -> List[EvalResult]:
    invoke = caller or call_chat_api
    results: List[EvalResult] = []

    for idx, case in enumerate(cases):
        start = time.perf_counter()
        try:
            data = invoke(
                base_url=base_url,
                api_key=api_key,
                model=model,
                prompt=case.prompt,
                system_prompt=case.system,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout,
            )
            elapsed_ms = int(round((time.perf_counter() - start) * 1000))
            text = extract_response_text(data)
            usage = data.get("usage") or {}

            prompt_toks = int(usage.get("prompt_tokens") or estimate_tokens(case.system + " " + case.prompt))
            comp_toks = int(usage.get("completion_tokens") or estimate_tokens(text))
            total_toks = int(usage.get("total_tokens") or (prompt_toks + comp_toks))

            hits, missing = evaluate_keywords(text, case.expected_keywords)
            status = "PASS" if (not case.expected_keywords or not missing) else "PARTIAL"

            results.append(
                EvalResult(
                    case_id=case.case_id,
                    category=case.category,
                    prompt=case.prompt,
                    model=model,
                    status=status,
                    latency_ms=elapsed_ms,
                    words=len(text.split()) if text else 0,
                    chars=len(text),
                    prompt_tokens=prompt_toks,
                    completion_tokens=comp_toks,
                    total_tokens=total_toks,
                    keyword_hits=hits,
                    keyword_total=len(case.expected_keywords),
                    missing_keywords=missing,
                    response=text,
                )
            )
        except Exception as exc:  # noqa: BLE001
            elapsed_ms = int(round((time.perf_counter() - start) * 1000))
            results.append(
                EvalResult(
                    case_id=case.case_id,
                    category=case.category,
                    prompt=case.prompt,
                    model=model,
                    status="ERROR",
                    latency_ms=elapsed_ms,
                    words=0,
                    chars=0,
                    prompt_tokens=0,
                    completion_tokens=0,
                    total_tokens=0,
                    keyword_hits=0,
                    keyword_total=len(case.expected_keywords),
                    missing_keywords=list(case.expected_keywords),
                    response="",
                    error=str(exc),
                )
            )

        if delay > 0 and idx < len(cases) - 1:
            time.sleep(delay)

    return results


def _md_escape(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def format_markdown_report(
    results: List[EvalResult],
    model: str,
    source_name: str,
    is_mock: bool = False,
) -> str:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    total = len(results)
    errors = sum(1 for r in results if r.status == "ERROR")
    passed = sum(1 for r in results if r.status == "PASS")
    ok_rows = [r for r in results if r.status != "ERROR"]
    avg_latency = int(round(sum(r.latency_ms for r in ok_rows) / len(ok_rows))) if ok_rows else 0
    avg_words = int(round(sum(r.words for r in ok_rows) / len(ok_rows))) if ok_rows else 0
    sum_tokens = sum(r.total_tokens for r in results)

    lines: List[str] = [
        "# LLM Prompt Evaluation Report",
        "",
        f"- **Generated:** {timestamp}",
        f"- **Source:** `{source_name}`",
        f"- **Model:** `{model}`" + (" *(mock mode)*" if is_mock else ""),
        f"- **Total Prompts:** {total} ({passed} passed, {total - passed - errors} partial, {errors} errors)",
        f"- **Avg Latency:** {avg_latency} ms",
        f"- **Avg Output Length:** {avg_words} words",
        f"- **Total Tokens:** {sum_tokens}",
        "",
        "## Summary Table",
        "",
        "| ID | Category | Status | Latency (ms) | Words | Tokens | Keywords |",
        "| --- | --- | --- | ---: | ---: | ---: | --- |",
    ]

    for r in results:
        kw_cell = f"{r.keyword_hits}/{r.keyword_total}" if r.keyword_total > 0 else "n/a"
        lines.append(
            f"| {_md_escape(r.case_id)} | {_md_escape(r.category)} | {r.status} | "
            f"{r.latency_ms} | {r.words} | {r.total_tokens} | {kw_cell} |"
        )

    lines.extend(["", "## Detailed Responses", ""])
    for r in results:
        lines.append(f"### {r.case_id} — {r.category} ({r.status})")
        lines.append("")
        lines.append(f"**Prompt:** {r.prompt}")
        lines.append("")
        if r.error:
            lines.append(f"**Error:** `{r.error}`")
        else:
            lines.append(
                f"**Metrics:** {r.latency_ms} ms | {r.words} words | {r.chars} chars | "
                f"{r.total_tokens} tokens (in: {r.prompt_tokens}, out: {r.completion_tokens})"
            )
            if r.keyword_total > 0:
                if r.missing_keywords:
                    lines.append(f"**Missing Keywords:** {', '.join(r.missing_keywords)}")
                else:
                    lines.append("**Keyword Check:** All expected keywords matched.")
            lines.append("")
            lines.append("```text")
            lines.append(r.response)
            lines.append("```")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def resolve_api_key(explicit_key: Optional[str]) -> str:
    if explicit_key:
        return explicit_key.strip()
    for env_var in ("GROQ_API_KEY", "LLM_API_KEY", "OPENAI_API_KEY"):
        val = os.environ.get(env_var, "").strip()
        if val:
            return val
    return ""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="prompt-bench",
        description="Batch-evaluate prompts against an OpenAI-compatible LLM API and export a Markdown report.",
    )
    parser.add_argument(
        "input_file",
        type=Path,
        help="Path to a .csv, .tsv, or .json file containing prompts.",
    )
    parser.add_argument(
        "-o", "--output",
        type=Path,
        default=Path("eval_report.md"),
        help="Output Markdown report path (default: eval_report.md).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        help="Optional path to also export raw evaluation results as JSON.",
    )
    parser.add_argument(
        "-m", "--model",
        default=None,
        help=f"Model ID to evaluate (default: env LLM_MODEL or {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help=f"Chat completions endpoint URL (default: env LLM_BASE_URL or Groq endpoint).",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="API key (defaults to GROQ_API_KEY / LLM_API_KEY / OPENAI_API_KEY from env or .env).",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=Path(".env"),
        help="Path to .env file (default: .env).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.2,
        help="Sampling temperature (default: 0.2).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=512,
        help="Maximum completion tokens per prompt (default: 512).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Optional delay in seconds between requests to stay under rate limits.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run offline with deterministic mock responses (no API key or network needed).",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    load_dotenv(args.env_file)

    try:
        cases = load_prompts(args.input_file)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"Error loading prompts: {exc}", file=sys.stderr)
        return 1

    model = args.model or os.environ.get("LLM_MODEL") or DEFAULT_MODEL
    base_url = args.base_url or os.environ.get("LLM_BASE_URL") or DEFAULT_BASE_URL
    api_key = resolve_api_key(args.api_key)

    if not args.mock and not api_key and "localhost" not in base_url and "127.0.0.1" not in base_url:
        print(
            "Error: No API key found. Set GROQ_API_KEY in .env / environment, pass --api-key, or use --mock.",
            file=sys.stderr,
        )
        return 1

    print(f"Running {len(cases)} prompt(s) on {model}" + (" [MOCK MODE]" if args.mock else "") + "...")
    caller = mock_chat_api if args.mock else call_chat_api
    results = run_evaluation(
        cases=cases,
        model=model,
        base_url=base_url,
        api_key=api_key,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        delay=args.delay,
        caller=caller,
    )

    for r in results:
        kw_note = f" | kw {r.keyword_hits}/{r.keyword_total}" if r.keyword_total else ""
        print(f"  [{r.status:7}] {r.case_id} ({r.latency_ms} ms, {r.words} words{kw_note})")

    report_md = format_markdown_report(
        results=results,
        model=model,
        source_name=args.input_file.name,
        is_mock=args.mock,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report_md, encoding="utf-8")
    print(f"\nSaved Markdown report: {args.output}")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps([asdict(r) for r in results], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"Saved JSON results:    {args.json_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
