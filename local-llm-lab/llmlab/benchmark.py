"""
Benchmarking utilities.

Usage pattern:
    prompts = load_prompts("prompts/benchmark_prompts.yaml")
    models  = load_models("models.yaml")
    client  = get_client("mock")
    results = run_benchmark(client, models, prompts)
    results_to_csv(results, "results/bench.csv")
    results_to_markdown(results, "results/bench.md")
"""

import csv
from dataclasses import dataclass

import yaml

from llmlab.clients import LLMClient


@dataclass
class PromptResult:
    """Holds the outcome of a single model × prompt evaluation."""

    model: str
    prompt_id: str
    prompt_text: str
    response: str
    latency_s: float
    response_len: int
    # Heuristic: a non-trivial response is longer than 10 characters.
    answered: bool


def load_prompts(path: str) -> list[dict]:
    """
    Load prompts from a YAML file.

    Expected format::

        - id: p1
          text: "What is ...?"

    Parameters
    ----------
    path:
        Filesystem path to the YAML file.

    Returns
    -------
    list[dict]
        Each dict has at minimum keys ``id`` and ``text``.
    """
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, list):
        raise ValueError(f"Expected a YAML list in {path!r}, got {type(data).__name__}")
    return data


def load_models(path: str) -> list[str]:
    """
    Load model names from a YAML file.

    Accepts two formats::

        # Format A — bare list
        - llama3.2
        - mistral

        # Format B — mapping with 'models' key
        models:
          - llama3.2
          - mistral

    Parameters
    ----------
    path:
        Filesystem path to the YAML file.
    """
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if isinstance(data, list):
        return [str(m) for m in data]
    if isinstance(data, dict) and "models" in data:
        return [str(m) for m in data["models"]]
    raise ValueError(
        f"Cannot parse models from {path!r}. "
        "Expected a YAML list or a mapping with a 'models' key."
    )


def run_benchmark(
    client: LLMClient,
    models: list[str],
    prompts: list[dict],
) -> list[PromptResult]:
    """
    Run every (model, prompt) combination and collect results.

    Parameters
    ----------
    client:
        An LLMClient instance (OllamaClient or MockClient).
    models:
        List of model name strings understood by the client.
    prompts:
        List of dicts with ``id`` and ``text`` keys.

    Returns
    -------
    list[PromptResult]
        One entry per (model × prompt) combination.
    """
    results: list[PromptResult] = []
    for model in models:
        for prompt in prompts:
            pid = prompt["id"]
            text = prompt["text"]
            response, latency = client.generate(text, model)
            rlen = len(response)
            results.append(
                PromptResult(
                    model=model,
                    prompt_id=pid,
                    prompt_text=text,
                    response=response,
                    latency_s=round(latency, 4),
                    response_len=rlen,
                    answered=rlen > 10,
                )
            )
    return results


def results_to_csv(results: list[PromptResult], path: str) -> None:
    """
    Write benchmark results to a CSV file.

    Parameters
    ----------
    results:
        Output from :func:`run_benchmark`.
    path:
        Destination file path (created or overwritten).
    """
    fieldnames = [
        "model",
        "prompt_id",
        "prompt_text",
        "response",
        "latency_s",
        "response_len",
        "answered",
    ]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow(
                {
                    "model": r.model,
                    "prompt_id": r.prompt_id,
                    "prompt_text": r.prompt_text,
                    "response": r.response,
                    "latency_s": r.latency_s,
                    "response_len": r.response_len,
                    "answered": r.answered,
                }
            )


def results_to_markdown(results: list[PromptResult], path: str) -> None:
    """
    Write a summary markdown table of benchmark results.

    Columns: model | prompt_id | latency_s | response_len | answered

    Parameters
    ----------
    results:
        Output from :func:`run_benchmark`.
    path:
        Destination file path (created or overwritten).
    """
    header = "| model | prompt_id | latency_s | response_len | answered |\n"
    separator = "|-------|-----------|-----------|--------------|----------|\n"
    rows = "".join(
        f"| {r.model} | {r.prompt_id} | {r.latency_s:.4f} | {r.response_len} | {r.answered} |\n"
        for r in results
    )
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("# Benchmark Results\n\n")
        fh.write(header)
        fh.write(separator)
        fh.write(rows)
