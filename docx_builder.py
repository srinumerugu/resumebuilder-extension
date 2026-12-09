import io
import docx
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

BLACK = RGBColor(0x00, 0x00, 0x00)


def _add_bottom_border(paragraph, color_hex="000000", size="8"):
    pPr = paragraph._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), size)
    bottom.set(qn("w:space"), "4")
    bottom.set(qn("w:color"), color_hex)
    pBdr.append(bottom)
    pPr.append(pBdr)


def _add_section_heading(doc, title):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(title.upper())
    r.bold = True
    r.font.size = Pt(11.5)
    r.font.color.rgb = BLACK
    _add_bottom_border(p, color_hex="000000", size="8")


def build_resume_docx(resume_data: dict) -> io.BytesIO:
    """Build an ATS-friendly 100% black-and-white Calibri .docx resume."""
    doc = docx.Document()

    # Exact locked-in margins
    for section in doc.sections:
        section.top_margin = Inches(0.55)
        section.bottom_margin = Inches(0.55)
        section.left_margin = Inches(0.65)
        section.right_margin = Inches(0.65)

    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10.5)
    style.font.color.rgb = BLACK

    # Header: Centered Bold Name (STRICTLY NO job title/tagline under the name)
    p_name = doc.add_paragraph()
    p_name.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_name.paragraph_format.space_before = Pt(0)
    p_name.paragraph_format.space_after = Pt(2)
    r_name = p_name.add_run(resume_data["name"].upper())
    r_name.bold = True
    r_name.font.size = Pt(18)
    r_name.font.color.rgb = BLACK

    # Header: Contact line
    p_contact = doc.add_paragraph()
    p_contact.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_contact.paragraph_format.space_before = Pt(0)
    p_contact.paragraph_format.space_after = Pt(8)
    r_contact = p_contact.add_run(
        f"{resume_data['email']}   |   {resume_data['phone']}"
    )
    r_contact.font.size = Pt(10)
    r_contact.font.color.rgb = BLACK

    # 1. Professional Summary
    _add_section_heading(doc, "Professional Summary")
    p_sum = doc.add_paragraph()
    p_sum.paragraph_format.space_before = Pt(2)
    p_sum.paragraph_format.space_after = Pt(6)
    p_sum.paragraph_format.line_spacing = 1.15
    r_sum = p_sum.add_run(resume_data["summary"])
    r_sum.font.color.rgb = BLACK

    # 2. Technical Skills
    _add_section_heading(doc, "Technical Skills")
    for item in resume_data.get("skills", []):
        p_sk = doc.add_paragraph()
        p_sk.paragraph_format.space_before = Pt(1)
        p_sk.paragraph_format.space_after = Pt(2.5)
        p_sk.paragraph_format.line_spacing = 1.12
        r_lbl = p_sk.add_run(f"{item['category']}: ")
        r_lbl.bold = True
        r_lbl.font.color.rgb = BLACK
        r_val = p_sk.add_run(item["items"])
        r_val.font.color.rgb = BLACK

    # 3. Professional Experience
    _add_section_heading(doc, "Professional Experience")
    for job in resume_data.get("experience", []):
        p_job = doc.add_paragraph()
        p_job.paragraph_format.space_before = Pt(6)
        p_job.paragraph_format.space_after = Pt(1)
        p_job.paragraph_format.keep_with_next = True
        r_jt = p_job.add_run(f"{job['title']}  —  {job['company']}")
        r_jt.bold = True
        r_jt.font.size = Pt(11)
        r_jt.font.color.rgb = BLACK

        p_dt = doc.add_paragraph()
        p_dt.paragraph_format.space_before = Pt(0)
        p_dt.paragraph_format.space_after = Pt(3)
        p_dt.paragraph_format.keep_with_next = True
        r_dt = p_dt.add_run(job["dates"])
        r_dt.italic = True
        r_dt.font.size = Pt(10)
        r_dt.font.color.rgb = BLACK

        for bullet in job.get("bullets", []):
            p_b = doc.add_paragraph(style="List Bullet")
            p_b.paragraph_format.space_before = Pt(0.5)
            p_b.paragraph_format.space_after = Pt(2)
            p_b.paragraph_format.line_spacing = 1.12
            r_b = p_b.add_run(bullet)
            r_b.font.color.rgb = BLACK

    # 4. Education
    _add_section_heading(doc, "Education")
    ed = resume_data["education"]
    p_ed = doc.add_paragraph()
    p_ed.paragraph_format.space_before = Pt(3)
    p_ed.paragraph_format.space_after = Pt(2)
    r_ed1 = p_ed.add_run(ed["school"])
    r_ed1.bold = True
    r_ed1.font.color.rgb = BLACK
    gpa_str = f" (GPA: {ed['gpa']})" if ed.get("include_gpa") and ed.get("gpa") else ""
    r_ed2 = p_ed.add_run(f" – {ed['degree']}{gpa_str}")
    r_ed2.font.color.rgb = BLACK

    # 5. Certifications
    certs = resume_data.get("certifications", [])
    if certs:
        _add_section_heading(doc, "Certifications")
        for cert in certs:
            p_c = doc.add_paragraph(style="List Bullet")
            p_c.paragraph_format.space_before = Pt(1)
            p_c.paragraph_format.space_after = Pt(2)
            r_c = p_c.add_run(cert)
            r_c.font.color.rgb = BLACK

    buffer = io.BytesIO()
    doc.save(buffer)
    buffer.seek(0)
    return buffer
