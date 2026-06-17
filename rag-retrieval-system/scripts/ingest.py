"""CLI script to ingest documents into the RAG service via HTTP."""

from __future__ import annotations

import argparse
import json
import sys

import httpx

BASE_URL = "http://localhost:8001"


def main() -> None:
    """Parse arguments and post to the /ingest endpoint."""
    parser = argparse.ArgumentParser(
        description="Ingest documents into the RAG retrieval service."
    )
    parser.add_argument(
        "--paths",
        nargs="+",
        metavar="FILE",
        default=[],
        help="One or more file paths to ingest.",
    )
    parser.add_argument(
        "--texts",
        nargs="+",
        metavar="TEXT",
        default=[],
        help="One or more inline text strings to ingest.",
    )
    args = parser.parse_args()

    if not args.paths and not args.texts:
        parser.error("Provide at least one --paths or --texts argument.")

    documents = [
        {"text": t, "source": f"inline_{i}", "metadata": {}}
        for i, t in enumerate(args.texts)
    ]

    payload = {"documents": documents, "paths": args.paths}

    try:
        response = httpx.post(f"{BASE_URL}/ingest", json=payload, timeout=60.0)
        response.raise_for_status()
        print(json.dumps(response.json(), indent=2))
    except httpx.HTTPStatusError as exc:
        print(f"HTTP error {exc.response.status_code}: {exc.response.text}", file=sys.stderr)
        sys.exit(1)
    except httpx.RequestError as exc:
        print(f"Request failed: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
