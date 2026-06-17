"""SkillScan Flask application."""

from __future__ import annotations

import os
import uuid

from flask import (
    Flask,
    jsonify,
    render_template,
    request,
    send_file,
    session,
)

from skillscan.config import (
    ALLOWED_EXTENSIONS,
    LLM_BACKEND,
    MAX_CONTENT_LENGTH,
    OUTPUT_FOLDER,
    UPLOAD_FOLDER,
)
from skillscan.config import BASE_DIR as _BASE_DIR

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY", "dev-secret-key-change-in-production")
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

# Ensure required directories exist
UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
(_BASE_DIR / "models").mkdir(parents=True, exist_ok=True)

MODEL_DIR = _BASE_DIR / "models"


def _allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def _model_loaded() -> bool:
    return (
        (MODEL_DIR / "classifier.joblib").exists()
        and (MODEL_DIR / "vectorizer.joblib").exists()
        and (MODEL_DIR / "label_encoder.joblib").exists()
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/")
def index():
    return render_template("index.html")


@app.route("/analyze", methods=["GET", "POST"])
def analyze():
    if request.method == "GET":
        return render_template("analyze.html")

    # POST — handle file upload
    if "resume" not in request.files:
        return render_template("analyze.html", error="No file selected.")

    file = request.files["resume"]
    if not file or file.filename == "":
        return render_template("analyze.html", error="No file selected.")

    if not _allowed_file(file.filename):
        return render_template(
            "analyze.html",
            error=f"Unsupported file type. Allowed: {', '.join(ALLOWED_EXTENSIONS)}",
        )

    # Save upload
    ext = file.filename.rsplit(".", 1)[1].lower()
    save_name = f"{uuid.uuid4().hex}.{ext}"
    save_path = UPLOAD_FOLDER / save_name
    file.save(str(save_path))

    # Extract text
    try:
        from skillscan.parsing import extract_text

        resume_text = extract_text(save_path)
    except Exception as exc:
        save_path.unlink(missing_ok=True)
        return render_template("analyze.html", error=f"Could not read file: {exc}")

    if not resume_text.strip():
        save_path.unlink(missing_ok=True)
        return render_template("analyze.html", error="Could not extract any text from the file.")

    # Classify
    predictions: list[tuple[str, float]] = []
    if _model_loaded():
        try:
            from skillscan.classifier import predict

            predictions = predict(resume_text, MODEL_DIR)
        except Exception:
            predictions = []

    predicted_roles = [label for label, _score in predictions[:3]]

    # Get feedback
    from skillscan.llm import get_resume_feedback

    feedback = get_resume_feedback(resume_text, predicted_roles)

    # Store context for chat
    session["chat_context"] = feedback[:1500]

    save_path.unlink(missing_ok=True)

    return render_template(
        "analyze.html",
        predictions=predictions[:6],
        feedback=feedback,
        filename=file.filename,
    )


@app.route("/generate", methods=["GET", "POST"])
def generate():
    if request.method == "GET":
        return render_template("generate.html")

    # Collect form data
    def _list(key: str) -> list[str]:
        return request.form.getlist(key)

    user_data: dict = {
        "name": request.form.get("name", ""),
        "email": request.form.get("email", ""),
        "phone": request.form.get("phone", ""),
        "linkedin": request.form.get("linkedin", ""),
        "github": request.form.get("github", ""),
        "summary": request.form.get("summary", ""),
        "skills": request.form.get("skills", ""),
        "experience": _build_experience(request),
        "education": _build_education(request),
        "projects": _build_projects(request),
    }

    # Try Gemini LaTeX, fall back to local template
    from skillscan.llm import generate_resume_latex
    from skillscan.latex import render_template as render_local, compile_pdf

    latex_source = generate_resume_latex(user_data)
    if latex_source is None:
        latex_source = render_local(user_data)

    # Try to compile PDF
    try:
        pdf_path = compile_pdf(latex_source, OUTPUT_FOLDER)
    except Exception:
        pdf_path = None

    if pdf_path and pdf_path.exists():
        return send_file(
            str(pdf_path),
            as_attachment=True,
            download_name="resume.pdf",
            mimetype="application/pdf",
        )

    # pdflatex not available — return .tex source
    tex_path = OUTPUT_FOLDER / "resume.tex"
    tex_path.write_text(latex_source, encoding="utf-8")
    return send_file(
        str(tex_path),
        as_attachment=True,
        download_name="resume.tex",
        mimetype="text/plain",
    )


@app.route("/chat", methods=["GET", "POST"])
def chat():
    if request.method == "GET":
        has_context = bool(session.get("chat_context"))
        llm_mode = LLM_BACKEND if not _needs_gemini_key() else "canned"
        return render_template("chat.html", has_context=has_context, llm_mode=llm_mode)

    # POST — AJAX
    data = request.get_json(silent=True) or {}
    message = data.get("message", "").strip()
    if not message:
        return jsonify({"reply": "Please enter a message."})

    context = session.get("chat_context", "")

    from skillscan.llm import chat as llm_chat

    reply = llm_chat(message, context)
    return jsonify({"reply": reply})


@app.get("/health")
def health():
    from skillscan.config import GEMINI_API_KEY

    llm_status = "gemini" if (GEMINI_API_KEY and LLM_BACKEND != "canned") else "canned"
    return jsonify({"status": "ok", "llm": llm_status, "model_loaded": _model_loaded()})


# ---------------------------------------------------------------------------
# Form helpers
# ---------------------------------------------------------------------------


def _build_experience(req) -> list[dict]:
    titles = req.form.getlist("exp_title")
    companies = req.form.getlist("exp_company")
    dates_list = req.form.getlist("exp_dates")
    descs = req.form.getlist("exp_description")

    entries = []
    for i, title in enumerate(titles):
        if title.strip():
            entries.append(
                {
                    "title": title,
                    "company": companies[i] if i < len(companies) else "",
                    "dates": dates_list[i] if i < len(dates_list) else "",
                    "description": descs[i] if i < len(descs) else "",
                }
            )
    return entries


def _build_education(req) -> list[dict]:
    degrees = req.form.getlist("edu_degree")
    institutions = req.form.getlist("edu_institution")
    dates_list = req.form.getlist("edu_dates")
    grades = req.form.getlist("edu_grade")

    entries = []
    for i, degree in enumerate(degrees):
        if degree.strip():
            entries.append(
                {
                    "degree": degree,
                    "institution": institutions[i] if i < len(institutions) else "",
                    "dates": dates_list[i] if i < len(dates_list) else "",
                    "grade": grades[i] if i < len(grades) else "",
                }
            )
    return entries


def _build_projects(req) -> list[dict]:
    names = req.form.getlist("proj_name")
    descs = req.form.getlist("proj_description")

    entries = []
    for i, name in enumerate(names):
        if name.strip():
            entries.append(
                {
                    "name": name,
                    "description": descs[i] if i < len(descs) else "",
                }
            )
    return entries


def _needs_gemini_key() -> bool:
    from skillscan.config import GEMINI_API_KEY

    return not GEMINI_API_KEY or LLM_BACKEND == "canned"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    port = int(os.getenv("PORT", 8003))
    app.run(host="0.0.0.0", port=port, debug=True)
