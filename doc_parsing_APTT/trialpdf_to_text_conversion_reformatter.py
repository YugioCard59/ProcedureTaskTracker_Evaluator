"""
Strict Annotation & Structural Hybrid PDF to Text Formatter
-------------------------------------------------------------------------------
Converts clinical procedure PDFs into a structured text format containing 
prominent labels (TITLE, SUBTITLE, STEP, RATIONALE, SUMMARY, CITATIONS, VERSION) 
optimized for json_builder.py ingestion. Requires explicit input and output 
directories.

Dependencies:
    pip install pdfplumber
"""

import argparse
import gc
import os
import re
import sys
from pathlib import Path
import pdfplumber


def classify_highlight_color(color_val) -> str:
    """Classifies annotation color values into TITLE (Yellow) or SUBTITLE (Green)."""
    if not color_val or not isinstance(color_val, (tuple, list)):
        return "NONE"

    rgb = [c * 255 if isinstance(c, float) and c <= 1.0 else c for c in color_val[:3]]
    r, g, b = rgb[0], rgb[1], rgb[2]

    # Yellow -> TITLE
    if r > 160 and g > 160 and b < 140:
        return "TITLE"

    # Green -> SUBTITLE
    if g > 120 and r < 180:
        return "SUBTITLE"

    return "NONE"


def get_annotation_rects(page) -> list[dict]:
    """Extracts highlight annotations and converts bottom-up Y coords to integer top-down space."""
    normalized = []
    page_height = float(page.height)
    annots = page.annots or []

    for a in annots:
        subtype = str(a.get("subtype", "")) or str(a.get("type", ""))
        if "Highlight" in subtype or "Square" in subtype:
            rect = a.get("rect")
            if rect and len(rect) == 4:
                x0, y0, x1, y1 = [float(v) for v in rect]
                top = page_height - y1
                bottom = page_height - y0
                role = classify_highlight_color(a.get("color"))

                normalized.append({
                    "x0": int(min(x0, x1)),
                    "x1": int(max(x0, x1)),
                    "top": int(min(top, bottom)),
                    "bottom": int(max(top, bottom)),
                    "role": role
                })
    return normalized


def is_text_highlighted(line_bbox: tuple, annots: list[dict]) -> str:
    """Checks if a text line's integer bounding box intersects with any annotation overlay."""
    x0, top, x1, bottom = line_bbox
    line_cx = (x0 + x1) / 2
    line_cy = (top + bottom) / 2

    for a in annots:
        if (a["x0"] - 10) <= line_cx <= (a["x1"] + 10) and (a["top"] - 8) <= line_cy <= (a["bottom"] + 8):
            return a["role"]
    return "NONE"


def is_explicit_step_start(text: str) -> bool:
    """Checks for numbered or lettered prefixes (1., A., I.)."""
    return bool(re.match(r"^(?:[IXVLCDM]+|\d+|[a-zA-Z])[\.\)]\s+", text.strip(), re.IGNORECASE))


def parse_pdf_document(pdf_path: str) -> tuple[str, list[tuple[str, str]]]:
    """Parses PDF pages, identifies highlights, cleans noise, and yields structured rows."""
    clean_path = os.path.abspath(pdf_path)
    if not os.path.exists(clean_path):
        raise FileNotFoundError(f"File not found: {clean_path}")

    ignore_patterns = [
        r"^S/U\b", r"^S\b", r"^U\b", r"^n\.d\.\b", r"Print Student's Name",
        r"Faculty Instructions", r"RECHECK", r"Completes procedure",
        r"Faculty Signature", r"Student Signature", r"End Time:", r"Start Time:",
        r"Comments:", r"Time:", r"Educational Use Only", r"Page \d+ of \d+"
    ]

    extracted_tagged_lines = []

    with pdfplumber.open(clean_path) as pdf:
        for page in pdf.pages:
            width = int(round(float(page.width)))
            height = int(round(float(page.height)))

            crop_box = (30, 60, width - 30, height - 60)
            cropped = page.crop(crop_box)
            annots = get_annotation_rects(page)

            words = cropped.extract_words(keep_blank_chars=False)
            if not words:
                continue

            lines_dict = {}
            for w in words:
                top_key = int(round(float(w["top"])))
                if top_key not in lines_dict:
                    lines_dict[top_key] = []
                lines_dict[top_key].append(w)

            for top_pos in sorted(lines_dict.keys()):
                line_words = sorted(lines_dict[top_pos], key=lambda x: x["x0"])
                line_text = " ".join(w["text"] for w in line_words).strip()

                line_text = re.sub(r"[\u2600-\u27BF\uE000-\uF8FF\u25A0-\u25FF\u2713\u2714]", "", line_text)
                line_text = re.sub(r"\b(S/U|2nd|3rd|n\.d\.|S|U)\b", "", line_text, flags=re.I).strip()

                if not line_text or any(re.search(pat, line_text, re.I) for pat in ignore_patterns):
                    continue

                line_bbox = (
                    int(min(w["x0"] for w in line_words)),
                    int(min(w["top"] for w in line_words)),
                    int(max(w["x1"] for w in line_words)),
                    int(max(w["bottom"] for w in line_words))
                )

                role = is_text_highlighted(line_bbox, annots)

                if role == "NONE":
                    if any(term in line_text for term in ["Entry Measures", "Exit Measures", "Physical Assessment"]):
                        role = "TITLE"
                    elif any(line_text.startswith(kw) for kw in ["Cardiovascular", "Respiratory", "Gastrointestinal", "Genitourinary", "Musculoskeletal", "Integumentary", "HEENT/Neurological", "Vital Signs", "Safety Assessment"]):
                        role = "SUBTITLE"

                extracted_tagged_lines.append((role, line_text))

    gc.collect()

    doc_title = ""
    structured_rows = []
    summary_items = []
    in_summary = False
    current_step = ""

    for idx, (role, text) in enumerate(extracted_tagged_lines):
        if idx == 0 and role == "TITLE" and not doc_title:
            doc_title = text
            continue

        if "Performance Summary" in text or "Summary Measures" in text:
            if current_step:
                structured_rows.append(("STEP", current_step))
                current_step = ""
            in_summary = True
            continue

        if in_summary:
            if role in ["TITLE", "SUBTITLE"]:
                in_summary = False
            else:
                summary_items.append(text)
                continue

        if role in ["TITLE", "SUBTITLE"]:
            if current_step:
                structured_rows.append(("STEP", current_step))
                current_step = ""
            structured_rows.append((role, text))
        else:
            if is_explicit_step_start(text):
                if current_step:
                    structured_rows.append(("STEP", current_step))
                current_step = text
            elif current_step:
                if re.search(r"[\.\?\!:]$", current_step) and text[0].isupper():
                    structured_rows.append(("STEP", current_step))
                    current_step = text
                else:
                    current_step += f" {text}"
            else:
                current_step = text

    if current_step:
        structured_rows.append(("STEP", current_step))

    if summary_items:
        combined_summary = "Performance Summary Measures: " + " ".join(summary_items)
        structured_rows.append(("SUMMARY_BLOCK", combined_summary))

    return doc_title, structured_rows


def generate_clean_text_file(input_path: Path, output_dir: Path) -> Path:
    """Parses the PDF and writes out a clean, structured text file into the target directory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{input_path.stem}_formatted.txt"

    doc_title, structured_rows = parse_pdf_document(str(input_path))

    with open(output_path, "w", encoding="utf-8") as f:
        if doc_title:
            clean_main_title = re.sub(r"^(TITLE|SUBTITLE|STEP|RATIONALE):\s*", "", doc_title, flags=re.I).strip()
            f.write(f"TITLE: {clean_main_title}\n")

        for row_type, text in structured_rows:
            clean_text = re.sub(r"^(TITLE|SUBTITLE|STEP|RATIONALE):\s*", "", text, flags=re.I).strip()

            if not clean_text:
                continue

            if row_type == "TITLE":
                f.write(f"TITLE: {clean_text}\n")
            elif row_type == "SUBTITLE":
                f.write(f"SUBTITLE: {clean_text}\n")
            elif row_type == "STEP":
                f.write(f"STEP: {clean_text}\n")
                f.write("RATIONALE:\n")
            elif row_type == "SUMMARY_BLOCK":
                f.write(f"SUMMARY: {clean_text}\n")

        # Append trailing metadata blocks required by json_builder.py
        f.write("CITATIONS:\n")
        f.write("VERSION:\n")

    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clinical Procedure PDF to Text Reformatter Pipeline.")
    # Both input and output are now strictly required parameters without hardcoded defaults
    parser.add_argument("input", type=Path, help="Path to input PDF file or directory.")
    parser.add_argument("output", type=Path, help="Path to target output directory.")

    args = parser.parse_args()

    try:
        if args.input.is_file():
            if args.input.suffix.lower() != ".pdf":
                print(f"❌ Error: '{args.input}' is not a valid PDF file.")
                sys.exit(1)
            print(f"📄 Processing single PDF: '{args.input.name}'...", flush=True)
            out_path = generate_clean_text_file(args.input, args.output)
            print(f"✨ Done! Saved text file to: '{out_path}'", flush=True)
        elif args.input.is_dir():
            print(f"📂 Scanning directory: '{args.input}'...", flush=True)
            pdf_files = [f for f in args.input.rglob("*.pdf") if not f.name.endswith("_formatted.txt") and not f.name.endswith("_clean.pdf")]
            for pdf_file in pdf_files:
                print(f"🔄 Processing: {pdf_file.name} ...", flush=True)
                out_path = generate_clean_text_file(pdf_file, args.output)
                print(f"  ✓ Saved text file to: '{out_path}'\n", flush=True)
            print("✨ Done processing all files!", flush=True)
        else:
            print(f"❌ Error: Path '{args.input}' does not exist.")
            sys.exit(1)
    except KeyboardInterrupt:
        print("\n\n⚠️ Process interrupted by user. Exiting safely...", flush=True)
        sys.exit(0)