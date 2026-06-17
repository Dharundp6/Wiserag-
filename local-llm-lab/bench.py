"""
bench.py — benchmark one or more LLM models against a prompt suite.

Usage examples
--------------
    # Offline smoke-test (no Ollama needed)
    python bench.py --backend mock

    # Real Ollama run with custom models/prompts
    python bench.py --models models.yaml --prompts prompts/benchmark_prompts.yaml

    # Write results elsewhere
    python bench.py --backend mock --out-dir /tmp/bench-out
"""

import argparse
import os
import sys

from llmlab.benchmark import (
    load_models,
    load_prompts,
    results_to_csv,
    results_to_markdown,
    run_benchmark,
)
from llmlab.clients import get_client
from llmlab.config import MODELS_CONFIG, RESULTS_DIR


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Benchmark LLM models against a prompt suite.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--models",
        default=MODELS_CONFIG,
        help="Path to a YAML file listing model names.",
    )
    p.add_argument(
        "--prompts",
        default=os.path.join("prompts", "benchmark_prompts.yaml"),
        help="Path to a YAML file containing benchmark prompts.",
    )
    p.add_argument(
        "--backend",
        choices=["ollama", "mock"],
        default=None,
        help="LLM backend to use (overrides LLM_BACKEND env var).",
    )
    p.add_argument(
        "--out-dir",
        default=RESULTS_DIR,
        help="Directory to write CSV and Markdown result files.",
    )
    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    # --- load inputs ---
    try:
        prompts = load_prompts(args.prompts)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error loading prompts: {exc}", file=sys.stderr)
        return 1

    try:
        models = load_models(args.models)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error loading models: {exc}", file=sys.stderr)
        return 1

    if not models:
        print("No models found in the models file.", file=sys.stderr)
        return 1

    print(f"Benchmarking {len(models)} model(s) × {len(prompts)} prompt(s) …")

    # --- run ---
    client = get_client(args.backend)
    try:
        results = run_benchmark(client, models, prompts)
    except RuntimeError as exc:
        print(f"Benchmark failed: {exc}", file=sys.stderr)
        return 1

    # --- write outputs ---
    os.makedirs(args.out_dir, exist_ok=True)
    csv_path = os.path.join(args.out_dir, "benchmark.csv")
    md_path = os.path.join(args.out_dir, "benchmark.md")

    results_to_csv(results, csv_path)
    results_to_markdown(results, md_path)

    # --- print summary ---
    answered = sum(1 for r in results if r.answered)
    avg_latency = sum(r.latency_s for r in results) / len(results) if results else 0.0

    print(f"\nResults ({len(results)} total):")
    print(f"  Answered:    {answered}/{len(results)}")
    print(f"  Avg latency: {avg_latency:.3f}s")
    print(f"  CSV:         {csv_path}")
    print(f"  Markdown:    {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
