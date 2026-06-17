"""LLM interface: Google Gemini with a canned-response fallback.

Set ``LLM=canned`` (or leave ``GEMINI_API_KEY`` unset) to use offline fallback.
"""

from __future__ import annotations

from skillscan.config import GEMINI_API_KEY, GEMINI_MODEL, LLM_BACKEND

# ---------------------------------------------------------------------------
# Canned (offline) responses
# ---------------------------------------------------------------------------

_CANNED_FEEDBACK = """
**Resume Feedback (offline mode)**

Your resume has been processed. Here are some general improvement tips:

- **Quantify achievements**: Use numbers to show impact (e.g., "improved performance by 30%").
- **Tailor keywords**: Mirror the language from the job description you're targeting.
- **Strong summary**: Open with a concise professional summary (2-3 sentences).
- **Skills section**: List technical skills prominently; group by category.
- **Action verbs**: Start each bullet with a strong verb (Built, Led, Designed, Optimised).
- **Education**: Include GPA only if above 3.5; list relevant coursework for entry-level roles.
- **Formatting**: Keep to 1 page (0-5 years exp.) or 2 pages max; use consistent fonts.

For personalised AI feedback, set ``GEMINI_API_KEY`` in your ``.env`` file.
""".strip()

_CANNED_CHAT = (
    "I'm in offline mode. For live AI responses, add your GEMINI_API_KEY to .env. "
    "In the meantime: focus on quantifiable achievements, use strong action verbs, "
    "and tailor your resume to each job description."
)

_CANNED_LATEX = None  # Signals: use local template instead


# ---------------------------------------------------------------------------
# Gemini client
# ---------------------------------------------------------------------------


def _is_gemini_available() -> bool:
    if LLM_BACKEND == "canned":
        return False
    if not GEMINI_API_KEY:
        return False
    try:
        import google.generativeai  # noqa: F401  # type: ignore

        return True
    except ImportError:
        return False


def get_resume_feedback(resume_text: str, predicted_roles: list[str]) -> str:
    """Return personalised resume feedback as a markdown string."""
    if not _is_gemini_available():
        return _CANNED_FEEDBACK

    import google.generativeai as genai  # type: ignore

    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel(GEMINI_MODEL)

    roles_str = ", ".join(predicted_roles[:3]) if predicted_roles else "unknown"
    prompt = (
        f"You are an expert career coach. Review the following resume and provide "
        f"specific, actionable feedback. The candidate appears suited for: {roles_str}.\n\n"
        f"Resume:\n{resume_text[:4000]}\n\n"
        f"Provide feedback in markdown with sections: Strengths, Areas to Improve, "
        f"Specific Suggestions, and Tailoring Tips for {roles_str}."
    )

    try:
        response = model.generate_content(prompt)
        return response.text.strip()
    except Exception as exc:
        return f"{_CANNED_FEEDBACK}\n\n*(Live feedback unavailable: {exc})*"


def generate_resume_latex(user_data: dict) -> str | None:
    """Generate LaTeX resume source from structured *user_data* via Gemini.

    Returns LaTeX string, or ``None`` if Gemini is unavailable (use local template).
    """
    if not _is_gemini_available():
        return None

    import google.generativeai as genai  # type: ignore

    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel(GEMINI_MODEL)

    prompt = (
        "Generate a clean, professional LaTeX resume using the moderncv package (style: classic, color: blue). "
        "Output ONLY valid LaTeX code with no explanation. "
        "Use the following structured data:\n\n"
        + _dict_to_prompt(user_data)
        + "\n\nOutput only the complete .tex file content."
    )

    try:
        response = model.generate_content(prompt)
        text = response.text.strip()
        # Strip markdown fences if present
        if text.startswith("```"):
            lines = text.split("\n")
            text = "\n".join(lines[1:-1]) if lines[-1] == "```" else "\n".join(lines[1:])
        return text
    except Exception:
        return None


def chat(message: str, context: str = "") -> str:
    """Return a chatbot reply. *context* is optional prior analysis text."""
    if not _is_gemini_available():
        return _CANNED_CHAT

    import google.generativeai as genai  # type: ignore

    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel(GEMINI_MODEL)

    system = (
        "You are SkillScan, a helpful career assistant specialising in resumes, "
        "job applications, and career development. Be concise and practical."
    )
    context_block = f"\n\nRecent resume analysis context:\n{context[:1500]}" if context else ""
    full_prompt = f"{system}{context_block}\n\nUser: {message}\nAssistant:"

    try:
        response = model.generate_content(full_prompt)
        return response.text.strip()
    except Exception as exc:
        return f"{_CANNED_CHAT} (Error: {exc})"


def _dict_to_prompt(data: dict) -> str:
    """Flatten a nested dict into a readable string for prompt injection."""
    lines = []
    for key, value in data.items():
        if isinstance(value, list):
            lines.append(f"{key}:")
            for item in value:
                if isinstance(item, dict):
                    lines.append("  - " + "; ".join(f"{k}: {v}" for k, v in item.items()))
                else:
                    lines.append(f"  - {item}")
        else:
            lines.append(f"{key}: {value}")
    return "\n".join(lines)
