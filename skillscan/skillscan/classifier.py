"""TF-IDF + KNN classifier for predicting job roles from resume text."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass


def train(
    texts: list[str],
    labels: list[str],
    model_dir: Path,
    n_neighbors: int = 5,
) -> dict[str, object]:
    """Train a TF-IDF vectorizer + KNN classifier and persist to *model_dir*.

    Returns a dict with keys ``vectorizer``, ``model``, ``label_encoder``.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore
    from sklearn.multiclass import OneVsRestClassifier  # type: ignore
    from sklearn.neighbors import KNeighborsClassifier  # type: ignore
    from sklearn.preprocessing import LabelEncoder  # type: ignore
    import joblib  # type: ignore

    model_dir.mkdir(parents=True, exist_ok=True)

    le = LabelEncoder()
    y = le.fit_transform(labels)

    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        stop_words="english",
        sublinear_tf=True,
    )
    X = vectorizer.fit_transform(texts)

    knn = KNeighborsClassifier(n_neighbors=min(n_neighbors, len(texts)))
    clf = OneVsRestClassifier(knn)

    # OneVsRestClassifier with KNN expects dense input for some sklearn versions
    clf.fit(X.toarray(), y)

    joblib.dump(vectorizer, model_dir / "vectorizer.joblib")
    joblib.dump(clf, model_dir / "classifier.joblib")
    joblib.dump(le, model_dir / "label_encoder.joblib")

    return {"vectorizer": vectorizer, "model": clf, "label_encoder": le}


def load_artifacts(model_dir: Path) -> tuple:
    """Load and return (vectorizer, classifier, label_encoder) from *model_dir*."""
    import joblib  # type: ignore

    vectorizer = joblib.load(model_dir / "vectorizer.joblib")
    clf = joblib.load(model_dir / "classifier.joblib")
    le = joblib.load(model_dir / "label_encoder.joblib")
    return vectorizer, clf, le


def predict(text: str, model_dir: Path) -> list[tuple[str, float]]:
    """Predict job roles for *text*.

    Returns a list of (label, confidence) tuples sorted descending by confidence.
    """

    vectorizer, clf, le = load_artifacts(model_dir)
    X = vectorizer.transform([text]).toarray()

    # Get probability-like scores via predict_proba or decision_function
    if hasattr(clf, "predict_proba"):
        scores = clf.predict_proba(X)[0]
    else:
        # KNN inside OvR may not have predict_proba in all configs; fall back
        raw = clf.decision_function(X)
        # Normalise to [0,1]
        mn, mx = raw.min(), raw.max()
        scores = (raw - mn) / (mx - mn + 1e-9) if mx > mn else raw

    labels = le.classes_
    pairs = sorted(zip(labels, scores.tolist()), key=lambda x: x[1], reverse=True)
    return pairs
