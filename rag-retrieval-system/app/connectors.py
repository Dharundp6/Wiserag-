"""Source connectors for loading documents from various origins."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path


class SourceConnector(ABC):
    """Abstract base class for document source connectors."""

    @abstractmethod
    def load(self) -> list[dict]:
        """Load documents from the source.

        Returns:
            List of dicts with keys:
              - text (str): The document text content.
              - source (str): Human-readable source identifier.
              - metadata (dict): Arbitrary key-value metadata.
        """


class LocalFileConnector(SourceConnector):
    """Connector that reads local .txt and .md files (or any text file)."""

    def __init__(self, paths: list[str]) -> None:
        """Initialise with a list of file paths.

        Args:
            paths: Absolute or relative paths to files to load.
        """
        self._paths = paths

    def load(self) -> list[dict]:
        """Read each file and return its content as a document.

        Unrecognised extensions are still read as UTF-8 text.

        Returns:
            List of document dicts (text, source, metadata).
        """
        documents: list[dict] = []
        for path_str in self._paths:
            path = Path(path_str)
            try:
                text = path.read_text(encoding="utf-8")
            except Exception as exc:
                raise OSError(f"Failed to read file '{path}': {exc}") from exc

            documents.append(
                {
                    "text": text,
                    "source": path.name,
                    "metadata": {
                        "filename": path.name,
                        "filepath": str(path.resolve()),
                        "extension": path.suffix.lower(),
                    },
                }
            )
        return documents
