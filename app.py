import json
import os
import re
import time
import traceback
from collections import Counter
from pathlib import Path
import requests
from dotenv import load_dotenv
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from docx_builder import build_resume_docx
from pdf_builder import build_resume_pdf

load_dotenv()

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()

BASE_MODEL_CHAIN = []
for _m in [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    GEMINI_MODEL,
    "gemini-3.8-flash",
    "gemini-3.6-flash",
]:
    if _m and _m not in BASE_MODEL_CHAIN:
        BASE_MODEL_CHAIN.append(_m)

# Cache the most recently successful model so future clicks skip slow/dead models
LAST_WORKING_MODEL = None

PROFILE_PATH = Path(__file__).parent / "profile.json"
with open(PROFILE_PATH, "r", encoding="utf-8") as f:
    MASTER_PROFILE = json.load(f)


def build_system_prompt(profile: dict) -> str:
    compact_exp = [
        {
            "role_index": idx,
            "title": j["title"],
            "company": j["company"],
            "dates": j["dates"],
            "facts": j["verified_facts"],
        }
        for idx, j in enumerate(profile["experience"])
    ]
    default_skills_json = json.dumps(profile.get("default_skills", []), separators=(",", ":"))
    return f"""You are a senior ATS Resume Strategist & Technical Editor for {profile['name']} ({profile['years_experience']}, {profile['education']['degree']}, {', '.join(profile['certifications'])}).

PRIMARY BASELINE RESUME & VERIFIED STACK:
- Core Stack: {', '.join(profile['verified_core_stack'])}
- Baseline Summary Style: {profile.get('default_summary', '')}
- Baseline Skill Groups: {default_skills_json}
- dbt Rule: {profile['training_notes']['dbt']}
- Verified Experience Facts:
{json.dumps(compact_exp, separators=(',', ':'))}

CORE PRINCIPLE — PRIMARY BASELINE + JD-DRIVEN ADAPTATION:
Treat the candidate's primary Data Engineer resume above as the starting foundation, and tailor every generation specifically to THIS Job Description (JD):

1. HARD SKIP: Set "hard_skip": true ONLY for Security Clearance (Secret, TS, Public Trust, DoD) or explicit "U.S. Citizenship Only" / ITAR / EAR. Never skip for W-2, no sponsorship, or USC/GC clauses—put those in "eligibility_flags".
2. STRICT SINGLE-ROLE COMMITMENT (NO SLASH/DUAL ROLES): If the JD uses a combined or slash title (e.g., "Data Engineer / Data Architect", "Data Engineer / Analyst"), pick ONLY ONE primary role in "target_role_title" that best fits THIS JD and the candidate's strongest fit—never output a slash title.
3. TARGET ROLE TITLE PLACEMENT (SUMMARY): Weave that single exact "target_role_title" naturally into the VERY FIRST SENTENCE of "summary" alongside "5+ years of experience". Write 4–5 crisp, high-signal sentences aligned to THIS JD while preserving key strengths from her baseline summary (ETL/ELT pipelines, Python/SQL/Spark/Databricks, Snowflake/Redshift/AWS data warehousing & dimensional modeling, data quality/observability/reconciliation/validation, Airflow/dbt/CI-CD, and stakeholder/BI/data-science collaboration). Never output a subtitle/tagline under her name.
4. SKILL TAXONOMY & MISSING JD KEYWORD INCLUSION: Start from her baseline skill categories separated by " · ", reorder/prioritize them for THIS JD, and include any relevant technical skills, languages, frameworks, tools, or domain terms from THIS JD that are missing from her baseline skills without fabricating false senior claims.
5. PUNCHY, JD-ALIGNED EXPERIENCE BULLETS: Return 3 arrays in "experience_bullets" matching role_index 0 (MarketSource, 5–7 bullets), role_index 1 (Verizon Wireless, 5–7 bullets), and role_index 2 (Ciena, 4 bullets). Keep the crisp, action-first style and verified details from her primary resume (such as the 22% pipeline execution time reduction via timestamp-based watermarking, change detection, and backfill strategies; Matillion/Glue/Airflow/Snowflake/Redshift/Databricks/Spark; Teradata-to-Snowflake migration; source-to-target reconciliation, schema validation, and anomaly detection; Confluence documentation and BI/Tableau/Power BI support) while re-weighting and phrasing bullets to match THIS JD.
6. CONCISENESS: Keep fit_check to max 5 key rows tied directly to THIS JD with short 1-line notes, recruiter_reply to ~90 words tailored to THIS JD, and interview_notes to 3 practical bullets tied to THIS JD.

Return ONLY valid JSON:
{{
  "hard_skip": false,
  "skip_reason": "",
  "eligibility_flags": [],
  "ats_audit_notes": ["short sanity note"],
  "target_role_title": "string",
  "suggested_filename": "Meher_Rani_Pusarla_<Role_Slug>.docx",
  "fit_check": [{{"requirement": "string", "status": "Match | Exceeds | Partial | Gap", "notes": "short note"}}],
  "summary": "string",
  "skills": [{{"category": "string", "items": "Skill 1 · Skill 2"}}],
  "experience_bullets": [["bullet1", "bullet2"], ["bullet1"], ["bullet1"]],
  "recruiter_reply": "string",
  "interview_notes": ["note1", "note2", "note3"]
}}"""


def run_ats_audit(jd_text: str, target_role_title: str, resume: dict) -> dict:
    """Programmatic ATS sanity check for single-role focus, title placement, density, and JD coverage."""
    summary_text = resume.get("summary", "")
    skills_text = " ".join(
        f"{s.get('category', '')} {s.get('items', '')}" for s in resume.get("skills", [])
    )
    bullets_text = " ".join(
        " ".join(job.get("bullets", [])) for job in resume.get("experience", [])
    )
    full_resume_text = f"{summary_text}\n{skills_text}\n{bullets_text}"
    full_lower = full_resume_text.lower()

    warnings = []

    has_slash_role = bool(re.search(r"\b[A-Za-z]+\s*(?:/|\\)\s*[A-Za-z]+", target_role_title or ""))
    if has_slash_role or re.search(
        r"\bdata\s+engineer\s*/\s*data\s+architect\b", jd_text, flags=re.IGNORECASE
    ):
        warnings.append(
            f"Dual/slash role detected; locked strictly to single target title: '{target_role_title}'."
        )

    title_in_summary = bool(
        target_role_title and target_role_title.lower() in summary_text.lower()
    )

    stop_words = {
        "with", "from", "that", "this", "using", "into", "across", "multiple",
        "enterprise", "systems", "support", "ensure", "including", "based",
        "build", "built", "design", "designed", "develop", "developed", "team",
        "teams", "work", "working", "experience", "years", "strong", "skills",
    }
    words = re.findall(r"\b[a-z][a-z0-9+#.-]{3,}\b", full_lower)
    counts = Counter(w for w in words if w not in stop_words)
    overused = [f"{w} ({c}x)" for w, c in counts.most_common(5) if c > 6]

    jd_candidates = set(
        re.findall(
            r"\b(?:Python|SQL|Java|JavaScript|React|TypeScript|Spark|PySpark|Databricks|"
            r"Snowflake|Redshift|Airflow|dbt|AWS|Azure|GCP|Glue|Lambda|S3|Athena|"
            r"Step Functions|EventBridge|SageMaker|Kafka|Terraform|Docker|Kubernetes|"
            r"Tableau|Power BI|Looker|Pandas|NumPy|Matillion|Teradata|DynamoDB|"
            r"Artificial Intelligence|Machine Learning|LLM|RAG|ETL|ELT|CI/CD|Git)\b",
            jd_text,
            flags=re.IGNORECASE,
        )
    )
    matched = sorted({t for t in jd_candidates if t.lower() in full_lower})
    missing = sorted({t for t in jd_candidates if t.lower() not in full_lower})

    if target_role_title and not title_in_summary:
        warnings.append(f"Target title '{target_role_title}' not exact-matched in summary.")
    if overused:
        warnings.append(f"High keyword repetition detected: {', '.join(overused)}.")
    if missing:
        warnings.append(f"JD terms not in resume text: {', '.join(missing[:6])}.")

    return {
        "single_role_enforced": not has_slash_role,
        "title_in_summary": title_in_summary,
        "matched_jd_terms": matched,
        "missing_jd_terms": missing,
        "overused_terms": overused,
        "warnings": warnings,
    }


def assemble_full_resume(ai_data: dict, include_gpa: bool) -> dict:
    """Merge AI-tailored text with verified static profile fields (no tagline under name)."""
    bullet_groups = ai_data.get("experience_bullets") or []
    assembled_exp = []
    for idx, job in enumerate(MASTER_PROFILE["experience"]):
        raw_bullets = (
            bullet_groups[idx]
            if idx < len(bullet_groups) and isinstance(bullet_groups[idx], list) and bullet_groups[idx]
            else job["verified_facts"]
        )
        cleaned_bullets = [str(b).strip() for b in raw_bullets if str(b).strip()]
        assembled_exp.append({
            "title": job["title"],
            "company": job["company"],
            "dates": job["dates"],
            "bullets": cleaned_bullets or job["verified_facts"],
        })

    raw_skills = ai_data.get("skills") or MASTER_PROFILE.get("default_skills", [])
    cleaned_skills = [
        {"category": str(s.get("category", "")).strip(), "items": str(s.get("items", "")).strip()}
        for s in raw_skills
        if isinstance(s, dict) and str(s.get("category", "")).strip() and str(s.get("items", "")).strip()
    ] or MASTER_PROFILE.get("default_skills", [])

    return {
        "name": MASTER_PROFILE["name"],
        "email": MASTER_PROFILE["email"],
        "phone": MASTER_PROFILE["phone"],
        "summary": (ai_data.get("summary") or MASTER_PROFILE.get("default_summary", "")).strip(),
        "skills": cleaned_skills,
        "experience": assembled_exp,
        "education": {
            "school": MASTER_PROFILE["education"]["school"],
            "degree": MASTER_PROFILE["education"]["degree"],
            "gpa": MASTER_PROFILE["education"]["gpa"],
            "include_gpa": include_gpa,
        },
        "certifications": MASTER_PROFILE["certifications"],
    }


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "model": LAST_WORKING_MODEL or BASE_MODEL_CHAIN[0],
        "fallback_models": BASE_MODEL_CHAIN,
    })


@app.route("/api/profile", methods=["GET"])
def get_profile():
    return jsonify(MASTER_PROFILE)


@app.route("/api/tailor", methods=["POST"])
def tailor_resume():
    global LAST_WORKING_MODEL
    start_ts = time.time()

    try:
        data = request.get_json(force=True) or {}
        jd_text = (data.get("jd_text") or "").strip()[:6500]
        recruiter_name = (data.get("recruiter_name") or "").strip()
        custom_instructions = (data.get("custom_instructions") or "").strip()
        include_gpa = bool(data.get("include_gpa", False))

        if not jd_text:
            return jsonify({"error": "Job description text is required."}), 400
        if not GEMINI_API_KEY:
            return jsonify({"error": "GEMINI_API_KEY is not configured on the server."}), 500

        user_prompt = f"JD:\n{jd_text}"
        if recruiter_name:
            user_prompt += f"\nRecruiter: {recruiter_name}"
        if custom_instructions:
            user_prompt += f"\nExtra instructions: {custom_instructions}"

        payload = {
            "systemInstruction": {"parts": [{"text": build_system_prompt(MASTER_PROFILE)}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0.25,
                "maxOutputTokens": 2800,
                "responseMimeType": "application/json",
            },
        }

        ordered_models = list(BASE_MODEL_CHAIN)
        if LAST_WORKING_MODEL and LAST_WORKING_MODEL in ordered_models:
            ordered_models.remove(LAST_WORKING_MODEL)
            ordered_models.insert(0, LAST_WORKING_MODEL)

        last_resp = None
        used_model = None

        for model_name in ordered_models:
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{model_name}:generateContent?key={GEMINI_API_KEY}"
            )
            try:
                resp = requests.post(url, json=payload, timeout=25)
            except requests.RequestException:
                continue

            last_resp = resp
            if resp.status_code == 200:
                used_model = model_name
                LAST_WORKING_MODEL = model_name
                break
            if resp.status_code in (404, 429, 500, 503, 504):
                continue
            return jsonify({
                "error": f"Gemini API error ({resp.status_code})",
                "details": resp.text,
            }), 502

        if not used_model or last_resp is None:
            code = last_resp.status_code if last_resp is not None else 503
            return jsonify({
                "error": f"All Gemini models are busy (last status: {code}). Try again in 20 seconds.",
                "details": last_resp.text if last_resp is not None else "",
            }), 503

        raw_text = last_resp.json()["candidates"][0]["content"]["parts"][0]["text"]
        try:
            ai_result = json.loads(raw_text)
        except json.JSONDecodeError:
            cleaned = re.sub(r"^```json\s*|\s*```$", "", raw_text.strip())
            ai_result = json.loads(cleaned)

        target_role_title = (ai_result.get("target_role_title") or "").strip()
        if "/" in target_role_title:
            target_role_title = target_role_title.split("/")[0].strip()

        assembled_resume = assemble_full_resume(ai_result, include_gpa)
        ats_audit = run_ats_audit(jd_text, target_role_title, assembled_resume)

        combined_flags = list(ai_result.get("eligibility_flags") or [])
        for w in ats_audit["warnings"]:
            if w not in combined_flags:
                combined_flags.append(f"ATS Check: {w}")

        interview_notes = list(ai_result.get("interview_notes") or [])
        for note in ai_result.get("ats_audit_notes") or []:
            if note and note not in interview_notes:
                interview_notes.append(f"Sanity Check: {note}")

        response_payload = {
            "hard_skip": bool(ai_result.get("hard_skip", False)),
            "skip_reason": ai_result.get("skip_reason", ""),
            "eligibility_flags": combined_flags,
            "target_role_title": target_role_title,
            "suggested_filename": ai_result.get("suggested_filename", "Meher_Rani_Pusarla_Resume.docx"),
            "fit_check": ai_result.get("fit_check", []),
            "ats_audit": ats_audit,
            "resume": assembled_resume,
            "recruiter_reply": ai_result.get("recruiter_reply", ""),
            "interview_notes": interview_notes,
            "used_model": used_model,
            "elapsed_sec": round(time.time() - start_ts, 1),
        }
        return jsonify(response_payload)

    except Exception as exc:
        traceback.print_exc()
        return jsonify({
            "error": f"Server error during tailoring: {str(exc)}",
        }), 500


@app.route("/api/export-docx", methods=["POST"])
def export_docx():
    data = request.get_json(force=True)
    resume_data = data.get("resume")
    filename = data.get("filename") or "Meher_Rani_Pusarla_Resume.docx"
    filename = re.sub(r"[^A-Za-z0-9._-]", "_", filename)
    if not filename.endswith(".docx"):
        filename += ".docx"

    if not resume_data:
        return jsonify({"error": "Missing resume JSON payload."}), 400

    docx_buffer = build_resume_docx(resume_data)
    return send_file(
        docx_buffer,
        as_attachment=True,
        download_name=filename,
        mimetype="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )


@app.route("/api/export-pdf", methods=["POST"])
def export_pdf():
    data = request.get_json(force=True)
    resume_data = data.get("resume")
    filename = data.get("filename") or "Meher_Rani_Pusarla_Resume.pdf"
    filename = re.sub(r"[^A-Za-z0-9._-]", "_", filename)
    filename = re.sub(r"\.docx$", "", filename, flags=re.IGNORECASE)
    if not filename.endswith(".pdf"):
        filename += ".pdf"

    if not resume_data:
        return jsonify({"error": "Missing resume JSON payload."}), 400

    pdf_buffer = build_resume_pdf(resume_data)
    return send_file(
        pdf_buffer,
        as_attachment=True,
        download_name=filename,
        mimetype="application/pdf",
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=True)
