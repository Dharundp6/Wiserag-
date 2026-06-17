"""LaTeX resume rendering and PDF compilation."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path


TEMPLATE_PATH = Path(__file__).parent.parent / "templates" / "resume_template.tex"


def render_template(user_data: dict) -> str:
    """Render the local LaTeX template with *user_data* via simple placeholder substitution."""
    template_src = TEMPLATE_PATH.read_text(encoding="utf-8")

    replacements = {
        "{{NAME}}": _safe(user_data.get("name")),
        "{{EMAIL}}": _safe(user_data.get("email")),
        "{{PHONE}}": _safe(user_data.get("phone")),
        "{{LINKEDIN}}": _safe(user_data.get("linkedin")),
        "{{GITHUB}}": _safe(user_data.get("github")),
        "{{SUMMARY}}": _safe(user_data.get("summary")),
        "{{SKILLS}}": _safe(user_data.get("skills")),
        "{{EXPERIENCE_BLOCK}}": _render_experience(user_data.get("experience", [])),
        "{{EDUCATION_BLOCK}}": _render_education(user_data.get("education", [])),
        "{{PROJECTS_BLOCK}}": _render_projects(user_data.get("projects", [])),
    }

    result = template_src
    for placeholder, value in replacements.items():
        result = result.replace(placeholder, value)
    return result


def compile_pdf(latex_source: str, output_dir: Path) -> Path | None:
    """Compile *latex_source* to a PDF in *output_dir*.

    Returns the path to the generated PDF, or ``None`` if pdflatex is absent.
    Raises ``subprocess.CalledProcessError`` on compilation failure.
    """
    pdflatex = shutil.which("pdflatex") or shutil.which("latexmk")
    if pdflatex is None:
        return None

    output_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        tex_file = tmp_path / "resume.tex"
        tex_file.write_text(latex_source, encoding="utf-8")

        cmd = [
            "pdflatex",
            "-interaction=nonstopmode",
            "-output-directory",
            str(tmp_path),
            str(tex_file),
        ]
        # Run twice for correct cross-references
        for _ in range(2):
            subprocess.run(cmd, check=True, capture_output=True, text=True, cwd=tmp)

        pdf_src = tmp_path / "resume.pdf"
        if not pdf_src.exists():
            return None

        output_path = output_dir / "resume.pdf"
        shutil.copy(pdf_src, output_path)
        return output_path


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _safe(value: object) -> str:
    if value is None:
        return ""
    # Escape basic LaTeX special characters
    s = str(value)
    for char, escaped in [("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#")]:
        s = s.replace(char, escaped)
    return s


def _render_experience(entries: list[dict]) -> str:
    if not entries:
        return ""
    lines = []
    for e in entries:
        title = _safe(e.get("title", ""))
        company = _safe(e.get("company", ""))
        dates = _safe(e.get("dates", ""))
        description = _safe(e.get("description", ""))
        lines.append(
            f"\\cventry{{{dates}}}{{{title}}}{{{company}}}{{}}{{}}{{\\small {description}}}"
        )
    return "\n".join(lines)


def _render_education(entries: list[dict]) -> str:
    if not entries:
        return ""
    lines = []
    for e in entries:
        degree = _safe(e.get("degree", ""))
        institution = _safe(e.get("institution", ""))
        dates = _safe(e.get("dates", ""))
        grade = _safe(e.get("grade", ""))
        lines.append(
            f"\\cventry{{{dates}}}{{{degree}}}{{{institution}}}{{}}{{}}{{Grade: {grade}}}"
        )
    return "\n".join(lines)


def _render_projects(entries: list[dict]) -> str:
    if not entries:
        return ""
    lines = ["\\begin{itemize}"]
    for p in entries:
        name = _safe(p.get("name", ""))
        desc = _safe(p.get("description", ""))
        lines.append(f"  \\item \\textbf{{{name}}}: {desc}")
    lines.append("\\end{itemize}")
    return "\n".join(lines)
