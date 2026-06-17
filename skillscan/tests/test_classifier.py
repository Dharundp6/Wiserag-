"""Tests for skillscan.classifier — all offline, no network required."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import pytest

from skillscan.classifier import train, predict
from skillscan.config import DATA_PATH

# Known role labels in sample_resumes.csv
KNOWN_LABELS = {
    "Data Scientist",
    "Web Developer",
    "Software Engineer",
    "DevOps Engineer",
    "Data Analyst",
    "Machine Learning Engineer",
}


@pytest.fixture(scope="module")
def trained_model_dir():
    """Train the classifier once per test session and return the model directory."""
    if not DATA_PATH.exists():
        pytest.skip(f"Sample data not found at {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    texts = df["resume_text"].tolist()
    labels = df["label"].tolist()

    with tempfile.TemporaryDirectory() as tmp:
        model_dir = Path(tmp)
        train(texts, labels, model_dir, n_neighbors=3)
        yield model_dir


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def test_train_creates_model_files():
    if not DATA_PATH.exists():
        pytest.skip(f"Sample data not found at {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    texts = df["resume_text"].tolist()
    labels = df["label"].tolist()

    with tempfile.TemporaryDirectory() as tmp:
        model_dir = Path(tmp)
        artifacts = train(texts, labels, model_dir, n_neighbors=3)

        assert (model_dir / "vectorizer.joblib").exists()
        assert (model_dir / "classifier.joblib").exists()
        assert (model_dir / "label_encoder.joblib").exists()

        assert "vectorizer" in artifacts
        assert "model" in artifacts
        assert "label_encoder" in artifacts


def test_train_returns_all_labels(trained_model_dir):
    results = predict("Python machine learning model training", trained_model_dir)
    returned_labels = {label for label, _score in results}
    # All labels should be present in predictions
    assert returned_labels == KNOWN_LABELS


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------


def test_predict_data_scientist(trained_model_dir):
    text = (
        "Experienced data scientist with expertise in Python scikit-learn "
        "TensorFlow pandas deep learning neural networks predictive modelling."
    )
    results = predict(text, trained_model_dir)
    assert len(results) > 0
    top_label = results[0][0]
    assert top_label in KNOWN_LABELS


def test_predict_web_developer(trained_model_dir):
    text = (
        "Full-stack web developer skilled in React Node.js Express MongoDB REST APIs "
        "JavaScript TypeScript frontend backend deployment Vercel."
    )
    results = predict(text, trained_model_dir)
    assert len(results) > 0
    top_label = results[0][0]
    assert top_label in KNOWN_LABELS


def test_predict_devops_engineer(trained_model_dir):
    text = (
        "DevOps engineer with Kubernetes Docker Terraform Ansible AWS CI/CD pipelines "
        "Prometheus Grafana infrastructure automation cloud deployment."
    )
    results = predict(text, trained_model_dir)
    assert len(results) > 0
    top_label = results[0][0]
    assert top_label in KNOWN_LABELS


def test_predict_returns_sorted_descending(trained_model_dir):
    text = "Software engineer Java Spring Boot microservices REST APIs databases SQL"
    results = predict(text, trained_model_dir)
    scores = [score for _label, score in results]
    assert scores == sorted(scores, reverse=True), "Results should be sorted by descending confidence"


def test_predict_scores_in_valid_range(trained_model_dir):
    text = "Machine learning engineer MLOps model deployment PyTorch TensorFlow"
    results = predict(text, trained_model_dir)
    for _label, score in results:
        assert 0.0 <= score <= 1.0 + 1e-6, f"Score {score} out of range [0, 1]"


def test_predict_all_known_labels_covered(trained_model_dir):
    text = "Data analyst SQL Python Tableau Power BI dashboards reporting"
    results = predict(text, trained_model_dir)
    labels = {label for label, _ in results}
    assert labels == KNOWN_LABELS
