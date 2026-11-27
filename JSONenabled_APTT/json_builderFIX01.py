"""786 JSON Config Builder module for procedure templates.

Reads a formatted procedure `.txt` file whose name ends with `_doc_<number>`
(supporting multi-digit tracking numbers into the thousands), validates all
required sections, steps, and keyword level tags, and writes a matching
`<filename>.json` file inside the local `configs/` folder.
"""

import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional


def create_configs_directory() -> Path:
    """Finds or creates the local 'configs' folder where JSON files will be saved.

    Returns:
        Path: A file-system path object pointing to the verified 'configs' folder.
    """
    config_dir = Path.cwd() / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    return config_dir


def extract_metadata_field(
    pattern: str,
    text: str,
    default: Optional[str] = "N/A",
    required_error: Optional[str] = None
) -> str:
    """Searches the document text for a single top-level label (like Title or Version).

    Args:
        pattern (str): The regex pattern matching the label and capturing its value.
        text (str): The full raw procedure text to search through.
        default (Optional[str]): Fallback text if the label is optional and missing.
        required_error (Optional[str]): Error message raised if a mandatory label is missing.

    Raises:
        ValueError: Triggered when `required_error` is set and the label is missing or blank.

    Returns:
        str: The cleaned text value found next to the label, or the `default` fallback.
    """
    match = re.search(pattern, text, re.MULTILINE | re.IGNORECASE)

    if match and match.group(1).strip():
        return match.group(1).strip()

    if required_error:
        raise ValueError(required_error)

    return default if default is not None else "N/A"


def parse_keywords(step_text: str, step_num: int) -> Dict[str, List[str]]:
    """Extracts scalable keyword level tags (L1, L2, L3, L4+) from a step's text.

    Requires at least one `L#: [...]` tag per step, while allowing empty brackets
    (`L1: []`) so programmers can populate keywords later.

    Args:
        step_text (str): The raw text belonging to one individual step.
        step_num (int): Sequential step number used for clear error reporting.

    Raises:
        ValueError: Triggered if no `L#: [...]` level tag appears in the step.

    Returns:
        Dict[str, List[str]]: Numerically sorted dictionary mapping each level
            (e.g., "L1", "L2", "L4") to a list of cleaned, lowercase keywords.
    """
    raw_keywords: Dict[int, List[str]] = {}
    kw_matches = re.findall(r"(?:^|\n)\s*L(\d+):\s*\[(.*?)\]", step_text, re.IGNORECASE)

    for level_num_str, kw_str in kw_matches:
        level_num = int(level_num_str)
        if level_num < 1:
            continue

        parsed_list = [k.strip().lower() for k in kw_str.split(",") if k.strip()]
        raw_keywords.setdefault(level_num, []).extend(parsed_list)

    if not raw_keywords:
        raise ValueError(
            f"Keywords Missing! Step {step_num} must define at least one keyword "
            f"level tag (e.g., 'L1: []' or 'L1: [term1, term2]')."
        )

    sorted_keywords: Dict[str, List[str]] = {
        f"L{lvl}": raw_keywords[lvl] for lvl in sorted(raw_keywords.keys())
    }
    return sorted_keywords


def parse_formatted_text_to_json(raw_text: str, doc_id: str) -> Optional[Path]:
    """Converts formatted procedure text into a validated JSON config file.

    Args:
        raw_text (str): Complete formatted procedure text.
        doc_id (str): Tracking identifier matching the source filename stem.
            Must end with '_doc_<number>' (e.g., 'APTT_doc_1042').

    Raises:
        ValueError: Triggered if the text is empty, `doc_id` lacks `_doc_<number>`,
            a path security check fails, or required tags are missing.

    Returns:
        Optional[Path]: Full path to the written `.json` file, or `None` on disk I/O error.
    """
    if not raw_text or not raw_text.strip():
        raise ValueError("Input Missing! Provided text document is empty.")

    # Sanitize filename stem while preserving letters, numbers, underscores, and hyphens
    safe_doc_id = re.sub(r"[^\w\-]", "_", doc_id.strip())

    # Enforce tracking suffix '_doc_<digits>' (supports 1 to any number of digits, e.g., _doc_1042)
    if not re.search(r"_doc_\d+$", safe_doc_id, re.IGNORECASE):
        raise ValueError(
            f"Invalid Filename/ID '{doc_id}'! Name must end with '_doc_###' "
            f"(e.g., 'procedure_doc_1' or 'procedure_doc_1042')."
        )

    config_dir = create_configs_directory()
    output_filepath = (config_dir / f"{safe_doc_id}.json").resolve()

    if not output_filepath.is_relative_to(config_dir.resolve()):
        raise ValueError("Security Violation: Invalid file destination path.")

    # Extract top-level metadata (Title is mandatory; optional fields default to "N/A")
    title = extract_metadata_field(
        r"^Title:\s*(.+)",
        raw_text,
        required_error="Title Missing! Document must include a 'Title: <text>' line."
    )
    summary = extract_metadata_field(r"^Summary:\s*(.+)", raw_text, default="N/A")
    citations = extract_metadata_field(r"^Citations:\s*(.+)", raw_text, default="N/A")
    version = extract_metadata_field(r"^Version:\s*(.+)", raw_text, default="N/A")

    # Split into section blocks (slicing [1:] skips top metadata before Section 1)
    section_blocks = re.split(r"(?:^|\n)Section\s*\d+:\s*", raw_text, flags=re.IGNORECASE)[1:]

    if not section_blocks:
        raise ValueError(
            "Section Missing! Document must contain at least one 'Section <number>: <title>' header."
        )

    sections: List[Dict[str, Any]] = []
    step_counter = 1

    for sec_idx, block in enumerate(section_blocks, start=1):
        lines = block.strip().split("\n")
        section_title = lines[0].strip() if lines else ""

        if not section_title:
            raise ValueError(
                f"Section Title Missing! Section {sec_idx} header has no title text."
            )

        body_text = "\n".join(lines[1:])
        step_blocks = re.split(r"(?:^|\n)Step\s*\d+:\s*", body_text, flags=re.IGNORECASE)[1:]

        if not step_blocks:
            raise ValueError(
                f"Step Missing! Section '{section_title}' must contain at least one "
                f"'Step <number>: <description>'."
            )

        steps: List[Dict[str, Any]] = []

        for s_block in step_blocks:
            s_lines = s_block.strip().split("\n")
            step_desc = s_lines[0].strip() if s_lines else ""

            if not step_desc:
                raise ValueError(
                    f"Step Description Missing! Step {step_counter} in section "
                    f"'{section_title}' has no description text."
                )

            rationale_match = re.search(r"(?:^|\n)\s*Rationale:\s*(.+)", s_block, re.IGNORECASE)
            rationale = rationale_match.group(1).strip() if rationale_match else "N/A"

            step_keywords = parse_keywords(s_block, step_counter)

            steps.append({
                "step_id": step_counter,
                "desc": step_desc,
                "rationale": rationale,
                "keywords": step_keywords
            })
            step_counter += 1

        sections.append({
            "section_title": section_title,
            "steps": steps
        })

    config_data = {
        "doc_id": safe_doc_id,
        "title": title,
        "summary": summary,
        "citations": citations,
        "version": version,
        "sections": sections
    }

    try:
        with open(output_filepath, "w", encoding="utf-8") as f:
            json.dump(config_data, f, indent=4)
        print(f"[JSON BUILDER] Configuration successfully written to: {output_filepath}")
        return output_filepath
    except (OSError, TypeError) as err:
        raise OSError(f"Failed to write JSON file to disk: {err}") from err


def process_text_file(filepath_str: str) -> Optional[Path]:
    """Reads a `_doc_###.txt` file from disk and converts it into a matching `.json` file.

    Args:
        filepath_str (str): Path to the input `.txt` file (e.g., 'APTT_doc_1024.txt').

    Raises:
        FileNotFoundError: If the specified file path does not exist.
        ValueError: If the file is not a `.txt` file, does not end in `_doc_###`,
            or fails content validation.
        OSError: If the file cannot be read due to permissions or encoding issues.

    Returns:
        Optional[Path]: Path to the generated `<stem>.json` file in `configs/`.
    """
    cleaned_path = filepath_str.strip().strip('"').strip("'")
    if not cleaned_path:
        raise ValueError("No file path was provided.")

    input_path = Path(cleaned_path)

    if not input_path.exists() or not input_path.is_file():
        raise FileNotFoundError(f"File not found at '{input_path}'.")

    if input_path.suffix.lower() != ".txt":
        raise ValueError(
            f"Unsupported file type '{input_path.suffix}'. Expected a '.txt' file."
        )

    # Extract filename without '.txt' (e.g., 'APTT_doc_1024.txt' -> 'APTT_doc_1024')
    doc_stem = input_path.stem

    # Normalize Windows/Mac line endings to '\n' upon reading
    try:
        raw_text = input_path.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\r", "\n")
    except UnicodeDecodeError as err:
        raise ValueError(f"File encoding error (expected UTF-8 text): {err}") from err

    return parse_formatted_text_to_json(raw_text, doc_stem)


def run_default_sample() -> Optional[Path]:
    """Runs the built-in sample template to demonstrate expected JSON output."""
    sample_text = """
Title: Activated Partial Thromboplastin Time (APTT) Standard Procedure
Summary: Automated coagulation procedure for measuring clotting times.
Citations: Clinical Laboratory Standards Institute (CLSI) Guidelines H21-A5.

Section 1: Preparation & Reagent Setup
Step 1: Check reagent temperature and confirm 37°C incubation.
Rationale: Enzymes require steady biological temperature for reliable kinetics.
L1: [check, reagent, temperature]
L2: []
L3: []
L4: []
    """
    return parse_formatted_text_to_json(sample_text, "APTT_SAMPLE_doc_1")


if __name__ == "__main__":
    # Accept file path from command line argument, or prompt the user interactively
    if len(sys.argv) > 1:
        target_file = sys.argv[1]
    else:
        target_file = input(
            "Enter path to the formatted text file (must end in _doc_###.txt): "
        ).strip()

    try:
        process_text_file(target_file)
    except (FileNotFoundError, ValueError, OSError) as error:
        print(f"\n[ERROR] Could not process document: {error}")
        choice = input("Would you like to run the default sample instead? (y/n): ").strip().lower()
        if choice in ("y", "yes"):
            run_default_sample()
        else:
            print("[JSON BUILDER] Exiting without generating a sample file.")