"""Train the TF-IDF + KNN classifier and evaluate on a held-out split."""

from __future__ import annotations

import sys

import pandas as pd  # type: ignore
from sklearn.model_selection import train_test_split  # type: ignore
from sklearn.metrics import classification_report  # type: ignore

from skillscan.config import DATA_PATH, BASE_DIR
from skillscan.classifier import train

MODEL_DIR = BASE_DIR / "models"


def main() -> None:
    if not DATA_PATH.exists():
        print(f"[error] Data file not found: {DATA_PATH}", file=sys.stderr)
        sys.exit(1)

    print(f"Loading data from {DATA_PATH} …")
    df = pd.read_csv(DATA_PATH)

    if "resume_text" not in df.columns or "label" not in df.columns:
        print("[error] CSV must have columns 'resume_text' and 'label'.", file=sys.stderr)
        sys.exit(1)

    df = df.dropna(subset=["resume_text", "label"])
    texts = df["resume_text"].tolist()
    labels = df["label"].tolist()

    unique_labels = sorted(set(labels))
    print(f"Classes ({len(unique_labels)}): {unique_labels}")
    print(f"Total samples: {len(texts)}")

    # Train / test split (80/20, stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    print(f"\nTraining on {len(X_train)} samples …")
    artifacts = train(X_train, y_train, MODEL_DIR, n_neighbors=3)

    vectorizer = artifacts["vectorizer"]
    clf = artifacts["model"]
    le = artifacts["label_encoder"]

    # Evaluate on test set
    X_test_vec = vectorizer.transform(X_test).toarray()
    y_pred_encoded = clf.predict(X_test_vec)
    y_pred = le.inverse_transform(y_pred_encoded)

    print("\n--- Evaluation on held-out test set ---")
    print(classification_report(y_test, y_pred, zero_division=0))

    print(f"\nModels saved to: {MODEL_DIR}")
    print("  vectorizer.joblib")
    print("  classifier.joblib")
    print("  label_encoder.joblib")
    print("\nTraining complete.")


if __name__ == "__main__":
    main()
