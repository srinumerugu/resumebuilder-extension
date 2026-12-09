import json
import os
import re
from pathlib import Path
import requests
from dotenv import load_dotenv
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from docx_builder import build_resume_docx
import random
import time

load_dotenv()

app = Flask(__name__)
CORS(app)

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

PROFILE_PATH = Path(__file__).parent / "profile.json"
with open(PROFILE_PATH, "r", encoding="utf-8") as f:
    MASTER_PROFILE = json.load(f)


def build_system_prompt(profile: dict) -> str:
    return f"""
You are an expert ATS Resume Architect & Career Strategist working exclusively for the candidate in the MASTER PROFILE below.

MASTER PROFILE (VERIFIED GROUND TRUTH):
{json.dumps(profile, indent=2)}

STRICT WORKFLOW RULES:
1. HARD SKIP RULES (check first):
   - Set "hard_skip": true ONLY IF the JD explicitly requires:
     (a) Any Security Clearance (Secret, Top Secret, TS/SCI, Public Trust clearance, DoD clearance), OR
     (b) Explicit "U.S. Citizenship Only" / ITAR / EAR "U.S. Person" legal restriction.
   - DO NOT skip for "No sponsorship", "W-2 only", "USC/GC", or standard visa clauses. Set "hard_skip": false and add a clear warning note in "eligibility_flags".

2. PROFESSIONAL SUMMARY TAILORING:
   - Rewrite completely to lead with the target JD's exact job title, years of experience ("5+ years"), target industry/domain angle, and top ATS keywords.
   - Mention Master's Degree in Data Science and relevant certifications (AWS Cloud Practitioner / SnowPro Core).
   - Keep it cohesive, impactful, and 4–6 sentences long.

3. TECHNICAL SKILLS TAILORING:
   - Group into 5–6 clean categories using middle-dot separators (" · ") inside "items".
   - Incorporate high-priority ATS keywords, tools, platforms, and industry concepts from the JD alongside the candidate's verified stack.
   - If the JD mentions dbt, ALWAYS include a dedicated category at the end:
     category: "dbt", items: "{profile['training_notes']['dbt']}"

4. PROFESSIONAL EXPERIENCE (STRICTLY GROUNDED):
   - Keep exact company names, locations, titles, and dates from MASTER PROFILE.
   - Reframe and prioritize verified achievements from verified_facts to highlight the target JD's responsibilities, domain, and keywords (e.g., AWS/Redshift vs. Snowflake/BI vs. STTM/governance vs. ML feature prep).
   - NEVER fabricate unverified employers, dates, metrics, or claim production experience with tools not present in verified_facts.
   - Output 4–6 strong, action-verb bullets per role.

5. OUTPUT FORMAT:
   Return ONLY valid JSON matching this exact schema:
   {{
     "hard_skip": false,
     "skip_reason": "",
     "eligibility_flags": ["string"],
     "target_role_title": "string",
     "suggested_filename": "Meher_Rani_Pusarla_<Role_Slug>.docx",
     "fit_check": [
       {{
         "requirement": "string",
         "status": "Match (Exceeds) | Match | Partial / Tailored | Gap / Tailored",
         "notes": "string"
       }}
     ],
     "resume": {{
       "name": "{profile['name']}",
       "email": "{profile['email']}",
       "phone": "{profile['phone']}",
       "summary": "string",
       "skills": [
         {{"category": "string", "items": "Skill 1 · Skill 2 · Skill 3"}}
       ],
       "experience": [
         {{
           "title": "string",
           "company": "string",
           "dates": "string",
           "bullets": ["string"]
         }}
       ],
       "education": {{
         "school": "{profile['education']['school']}",
         "degree": "{profile['education']['degree']}",
         "gpa": "{profile['education']['gpa']}",
         "include_gpa": false
       }},
       "certifications": {json.dumps(profile['certifications'])}
     }},
     "recruiter_reply": "Concise, ready-to-paste email reply tailored to the recruiter and JD.",
     "interview_notes": ["3 concise bullet points covering gap framing & key technical talking points"]
   }}
"""


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": GEMINI_MODEL})


@app.route("/api/profile", methods=["GET"])
def get_profile():
    return jsonify(MASTER_PROFILE)


@app.route("/api/tailor", methods=["POST"])
def tailor_resume():
    data = request.get_json(force=True)
    jd_text = (data.get("jd_text") or "").strip()
    recruiter_name = (data.get("recruiter_name") or "").strip()
    custom_instructions = (data.get("custom_instructions") or "").strip()
    include_gpa = bool(data.get("include_gpa", False))

    if not jd_text:
        return jsonify({"error": "Job description text is required."}), 400
    if not GEMINI_API_KEY:
        return jsonify({"error": "GEMINI_API_KEY is not configured on the server."}), 500

    user_prompt = f"JOB DESCRIPTION / RECRUITER EMAIL:\n{jd_text}\n"
    if recruiter_name:
        user_prompt += f"\nRECRUITER NAME: {recruiter_name}\n"
    if custom_instructions:
        user_prompt += f"\nEXTRA USER INSTRUCTIONS: {custom_instructions}\n"

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
    )
    payload = {
        "systemInstruction": {"parts": [{"text": build_system_prompt(MASTER_PROFILE)}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "temperature": 0.25,
            "responseMimeType": "application/json",
        },
    }

    try:
        resp = requests.post(url, json=payload, timeout=90)
    except requests.RequestException as exc:
        return jsonify({"error": f"Network error calling Gemini API: {exc}"}), 502

    if resp.status_code != 200:
        return jsonify({"error": f"Gemini API error ({resp.status_code})", "details": resp.text}), 502

    raw_text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
    try:
        result = json.loads(raw_text)
    except json.JSONDecodeError:
        cleaned = re.sub(r"^```json\s*|\s*```$", "", raw_text.strip())
        result = json.loads(cleaned)

    if isinstance(result.get("resume"), dict) and isinstance(result["resume"].get("education"), dict):
        result["resume"]["education"]["include_gpa"] = include_gpa

    return jsonify(result)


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


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=True)
