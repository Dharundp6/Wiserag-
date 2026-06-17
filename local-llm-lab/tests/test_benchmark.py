"""
Tests for llmlab.benchmark and llmlab.clients.

All tests are fully offline — MockClient is used throughout.
"""

import os

import pytest

from llmlab.benchmark import (
    PromptResult,
    load_prompts,
    results_to_csv,
    results_to_markdown,
    run_benchmark,
)
from llmlab.clients import MockClient


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def mock_client() -> MockClient:
    return MockClient()


@pytest.fixture()
def sample_prompts() -> list[dict]:
    return [
        {"id": "p1", "text": "What is the capital of France?"},
        {"id": "p2", "text": "Explain a list vs a tuple."},
        {"id": "p3", "text": "Write a haiku about bugs."},
    ]


@pytest.fixture()
def sample_models() -> list[str]:
    return ["model-a", "model-b"]


@pytest.fixture()
def benchmark_results(
    mock_client: MockClient,
    sample_models: list[str],
    sample_prompts: list[dict],
) -> list[PromptResult]:
    return run_benchmark(mock_client, sample_models, sample_prompts)


# ---------------------------------------------------------------------------
# Client tests
# ---------------------------------------------------------------------------


def test_mock_client_generate(mock_client: MockClient) -> None:
    """generate() returns a non-empty string and a positive float latency."""
    response, latency = mock_client.generate("Hello?", "test-model")

    assert isinstance(response, str)
    assert len(response) > 0
    assert isinstance(latency, float)
    assert latency >= 0.0


def test_mock_client_deterministic(mock_client: MockClient) -> None:
    """Same inputs always produce the same response text."""
    r1, _ = mock_client.generate("Deterministic prompt", "same-model")
    r2, _ = mock_client.generate("Deterministic prompt", "same-model")
    assert r1 == r2


# ---------------------------------------------------------------------------
# Benchmark shape tests
# ---------------------------------------------------------------------------


def test_run_benchmark_shape(
    mock_client: MockClient,
    sample_models: list[str],
    sample_prompts: list[dict],
) -> None:
    """2 models × 3 prompts must produce exactly 6 PromptResult entries."""
    results = run_benchmark(mock_client, sample_models, sample_prompts)
    assert len(results) == 6  # 2 * 3


def test_run_benchmark_result_types(benchmark_results: list[PromptResult]) -> None:
    """Every PromptResult should have the expected field types."""
    for r in benchmark_results:
        assert isinstance(r.model, str)
        assert isinstance(r.prompt_id, str)
        assert isinstance(r.prompt_text, str)
        assert isinstance(r.response, str)
        assert isinstance(r.latency_s, float)
        assert isinstance(r.response_len, int)
        assert isinstance(r.answered, bool)


# ---------------------------------------------------------------------------
# CSV / Markdown output tests
# ---------------------------------------------------------------------------


def test_results_to_csv(benchmark_results: list[PromptResult], tmp_path: str) -> None:
    """CSV must exist, contain a header row, and 6 data rows."""
    csv_path = os.path.join(str(tmp_path), "bench.csv")
    results_to_csv(benchmark_results, csv_path)

    assert os.path.isfile(csv_path)

    with open(csv_path, encoding="utf-8") as fh:
        lines = fh.readlines()

    # First line is the header; remaining lines are data rows.
    assert len(lines) == 7  # 1 header + 6 data rows
    header = lines[0]
    assert "model" in header
    assert "latency_s" in header


def test_results_to_markdown(
    benchmark_results: list[PromptResult], tmp_path: str
) -> None:
    """Markdown file must exist and contain a table header with pipe characters."""
    md_path = os.path.join(str(tmp_path), "bench.md")
    results_to_markdown(benchmark_results, md_path)

    assert os.path.isfile(md_path)

    with open(md_path, encoding="utf-8") as fh:
        content = fh.read()

    # A markdown table must have pipe characters.
    assert "|" in content
    # Column headers should be present.
    assert "model" in content
    assert "latency_s" in content


# ---------------------------------------------------------------------------
# load_prompts helper test (uses tmp_path)
# ---------------------------------------------------------------------------


def test_load_prompts(tmp_path: str) -> None:
    """load_prompts() parses a YAML list correctly."""
    import yaml

    data = [{"id": "x1", "text": "A question?"}, {"id": "x2", "text": "Another?"}]
    yaml_path = os.path.join(str(tmp_path), "prompts.yaml")
    with open(yaml_path, "w", encoding="utf-8") as fh:
        yaml.dump(data, fh)

    loaded = load_prompts(yaml_path)
    assert len(loaded) == 2
    assert loaded[0]["id"] == "x1"
