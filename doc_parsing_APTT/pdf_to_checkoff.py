import re
import sys
from pathlib import Path
from pypdf import PdfReader

# Matches S\U1, S\U 2, S/U1, etc.
SU_NUMBERED_RE = re.compile(r"\bs\s*[\\\/]\s*u\s*\d*\b", re.IGNORECASE)

# Matches parentheses and common checkmarks / box characters
PARENS_AND_MARKS_RE = re.compile(
    r"[()]|[✓✔☑☐□■▪▫❏❑❖✦✗✘]+"
)


def extract_text_from_pdf(pdf_path: Path) -> str:
    """Extracts text from all pages of a PDF."""
    reader = PdfReader(str(pdf_path))
    pages_text = []
    for page in reader.pages:
        text = page.extract_text() or ""
        pages_text.append(text)
    return "\n".join(pages_text)


def clean_pdf_lines(raw_text: str) -> list[str]:
    """Removes form headers/footers, S\\U# tokens, parentheses, checkmarks/boxes, and normalizes lines."""
    ignore_patterns = [
        r"^print student'?s? name:?$",
        r"^student name:?$",
        r"^date:?$",
        r"^s[\\/]u\d*$",
        r"^(1st|2nd|3rd)\s*[✓v]?$",
        r"^\*?\s*for educational use only\*?",
        r"^page \d+ of \d+",
        r"^revised\s+[\d/.,\s]+",
        r"^points$",
        r"^faculty instructions:",
    ]
    cleaned = []
    for line in raw_text.splitlines():
        line = SU_NUMBERED_RE.sub("", line)
        line = PARENS_AND_MARKS_RE.sub("", line)
        line = re.sub(r"\s+", " ", line).strip()
        if not line:
            continue
        if any(re.match(pat, line, re.IGNORECASE) for pat in ignore_patterns):
            continue
        if re.match(r"^\d{1,2}$", line):
            continue
        cleaned.append(line)
    return cleaned


def convert_lines_to_checkoff_txt(lines: list[str], pdf_stem: str) -> str:
    """Parses cleaned PDF lines into the exact schema used by skills_checkoff_autobuilder.html."""
    title = lines[0] if lines else pdf_stem.replace("_", " ")
    version = ""
    for line in lines:
        ver_match = re.search(r"Revised\s+([\d/.,\s]+)", line, re.IGNORECASE)
        if ver_match:
            version = ver_match.group(1).strip()
            break

    step_start_re = re.compile(r"^(\*?)\s*(\d+)\.\s+(.*)")
    substep_re = re.compile(r"^([a-z]|[ivx]+)\.\s+(.*)", re.IGNORECASE)
    section_keywords = re.compile(
        r"(measures|administration|assessment|check|placement|residual|exit|entry|prepare|summary|documentation|supplies|checklist)",
        re.IGNORECASE,
    )

    sections = []
    current_section = {"title": "General Procedure", "steps": []}
    current_step = None

    for line in lines[1:]:
        if re.match(r"^(faculty signature|student signature|recheck\s*-|comments:|start time:)", line, re.IGNORECASE):
            break

        step_match = step_start_re.match(line)
        if step_match:
            if current_step:
                current_section["steps"].append(current_step)
            is_critical = bool(step_match.group(1))
            step_text = step_match.group(3).strip()
            current_step = {
                "isCritical": is_critical,
                "text": step_text,
                "rationale": "",
            }
            continue

        is_short_heading = (
            len(line) < 75
            and not line.endswith(".")
            and not substep_re.match(line)
            and section_keywords.search(line)
        )
        if is_short_heading and not line.startswith("*"):
            if current_step:
                current_section["steps"].append(current_step)
                current_step = None
            if current_section["steps"]:
                sections.append(current_section)
            current_section = {"title": line.rstrip(":"), "steps": []}
            continue

        if current_step:
            current_step["text"] += " " + line

    if current_step:
        current_section["steps"].append(current_step)
    if current_section["steps"]:
        sections.append(current_section)

    if not sections:
        sections = [
            {
                "title": "Imported Content (Review Needed)",
                "steps": [{"isCritical": False, "text": " ".join(lines[1:10]), "rationale": ""}],
            }
        ]

    out = [
        f"Title: {title}",
        f"Summary: Imported from {pdf_stem}.pdf — review and refine steps as needed.",
        "Citations: Clinical Skills Checklist",
    ]
    if version:
        out.append(f"Version: {version}")

    for s_idx, sec in enumerate(sections, start=1):
        out.append("")
        out.append(f"Section {s_idx}: {sec['title']}")
        for st_idx, step in enumerate(sec["steps"], start=1):
            prefix = "* " if step["isCritical"] else ""
            out.append(f"Step {st_idx}: {prefix}{step['text']}")
            out.append("L1: []")
            if st_idx < len(sec["steps"]):
                out.append("")

    return "\n".join(out)


def process_pdf(pdf_path: Path, output_dir: Path) -> Path:
    raw = extract_text_from_pdf(pdf_path)
    lines = clean_pdf_lines(raw)
    txt_content = convert_lines_to_checkoff_txt(lines, pdf_path.stem)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / f"{pdf_path.stem}.txt"
    out_file.write_text(txt_content, encoding="utf-8")
    print(f"Created: {out_file}")
    return out_file


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python pdf_to_checkoff.py <path-to-pdf-or-folder>")
        sys.exit(1)

    target = Path(sys.argv[1]).expanduser()
    out_folder = Path("converted_checkoffs")

    if target.is_file() and target.suffix.lower() == ".pdf":
        process_pdf(target, out_folder)
    elif target.is_dir():
        pdfs = sorted(target.glob("*.pdf"))
        if not pdfs:
            print(f"No PDFs found in {target}")
        for pdf in pdfs:
            process_pdf(pdf, out_folder)
    else:
        print(f"Invalid path: {target}")