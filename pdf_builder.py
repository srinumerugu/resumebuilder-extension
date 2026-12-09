import io
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
)

BLACK = colors.HexColor("#000000")


def _clean(text: str) -> str:
    """Escape XML entities and normalize rare Unicode chars for built-in PDF fonts."""
    s = str(text or "")
    replacements = {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": " — ",
        "\u00b7": " · ",
        "\u2022": "-",
        "\u00a0": " ",
    }
    for k, v in replacements.items():
        s = s.replace(k, v)
    # Strip any remaining non-WinAnsi characters safely
    s = s.encode("cp1252", errors="ignore").decode("cp1252")
    return escape(s)


def build_resume_pdf(resume_data: dict) -> io.BytesIO:
    """Build an ATS-friendly 100% black-and-white PDF matching docx_builder.py."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        title=f"{resume_data.get('name', 'Resume')} Resume",
    )

    name_style = ParagraphStyle(
        "Name",
        fontName="Helvetica-Bold",
        fontSize=17,
        leading=21,
        alignment=TA_CENTER,
        textColor=BLACK,
        spaceAfter=2,
    )
    contact_style = ParagraphStyle(
        "Contact",
        fontName="Helvetica",
        fontSize=9.5,
        leading=12,
        alignment=TA_CENTER,
        textColor=BLACK,
        spaceAfter=8,
    )
    heading_style = ParagraphStyle(
        "SectionHeading",
        fontName="Helvetica-Bold",
        fontSize=11,
        leading=14,
        alignment=TA_LEFT,
        textColor=BLACK,
        spaceBefore=9,
        spaceAfter=2,
        keepWithNext=True,
    )
    body_style = ParagraphStyle(
        "Body",
        fontName="Helvetica",
        fontSize=10,
        leading=13.5,
        alignment=TA_LEFT,
        textColor=BLACK,
        spaceAfter=4,
    )
    skill_style = ParagraphStyle(
        "Skill",
        fontName="Helvetica",
        fontSize=9.8,
        leading=13,
        alignment=TA_LEFT,
        textColor=BLACK,
        spaceAfter=2.5,
    )
    job_title_style = ParagraphStyle(
        "JobTitle",
        fontName="Helvetica-Bold",
        fontSize=10.5,
        leading=13.5,
        textColor=BLACK,
        spaceBefore=5,
        spaceAfter=1,
        keepWithNext=True,
    )
    job_date_style = ParagraphStyle(
        "JobDate",
        fontName="Helvetica-Oblique",
        fontSize=9.5,
        leading=12,
        textColor=BLACK,
        spaceAfter=2.5,
        keepWithNext=True,
    )
    bullet_style = ParagraphStyle(
        "Bullet",
        fontName="Helvetica",
        fontSize=9.8,
        leading=13,
        textColor=BLACK,
        leftIndent=14,
        firstLineIndent=-8,
        spaceAfter=2,
    )

    story = []

    def add_section_heading(title: str):
        story.append(Paragraph(_clean(title.upper()), heading_style))
        story.append(
            HRFlowable(
                width="100%",
                thickness=0.9,
                color=BLACK,
                spaceBefore=0,
                spaceAfter=4,
            )
        )

    # Header: Centered Bold Name (STRICTLY NO job title/tagline)
    story.append(Paragraph(_clean(resume_data["name"].upper()), name_style))
    contact_line = f"{resume_data['email']}   |   {resume_data['phone']}"
    story.append(Paragraph(_clean(contact_line), contact_style))

    # 1. Professional Summary
    add_section_heading("Professional Summary")
    story.append(Paragraph(_clean(resume_data.get("summary", "")), body_style))

    # 2. Technical Skills
    add_section_heading("Technical Skills")
    for item in resume_data.get("skills", []):
        cat = _clean(item.get("category", ""))
        vals = _clean(item.get("items", ""))
        story.append(Paragraph(f"<b>{cat}:</b> {vals}", skill_style))

    # 3. Professional Experience
    add_section_heading("Professional Experience")
    for job in resume_data.get("experience", []):
        header_block = [
            Paragraph(_clean(f"{job['title']} — {job['company']}"), job_title_style),
            Paragraph(_clean(job["dates"]), job_date_style),
        ]
        bullets = job.get("bullets", [])
        if bullets:
            # Keep title, dates, and first bullet together across page breaks
            header_block.append(Paragraph(f"•  {_clean(bullets[0])}", bullet_style))
            story.append(KeepTogether(header_block))
            for b in bullets[1:]:
                story.append(Paragraph(f"•  {_clean(b)}", bullet_style))
        else:
            story.append(KeepTogether(header_block))

    # 4. Education
    add_section_heading("Education")
    ed = resume_data["education"]
    gpa_str = f" (GPA: {ed['gpa']})" if ed.get("include_gpa") and ed.get("gpa") else ""
    ed_html = f"<b>{_clean(ed['school'])}</b> – {_clean(ed['degree'] + gpa_str)}"
    story.append(Paragraph(ed_html, body_style))

    # 5. Certifications
    certs = resume_data.get("certifications", [])
    if certs:
        add_section_heading("Certifications")
        for cert in certs:
            story.append(Paragraph(f"•  {_clean(cert)}", bullet_style))

    story.append(Spacer(1, 2))
    doc.build(story)
    buffer.seek(0)
    return buffer