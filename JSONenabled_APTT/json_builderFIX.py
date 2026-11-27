"""786 JSON Config Builder module for procedure templates.

Reads a specially formatted text document describing a step-by-step procedure,
validates that all required headings and keyword placeholders exist, and converts
the document into a clean, structured JSON file inside the local `configs/` folder.
"""

import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional


def create_configs_directory() -> Path:
    """Finds or creates the local 'configs' folder where JSON files will be saved.

    Args:
        None

    Returns:
        Path: A file-system path object pointing to the verified 'configs' folder.
    """
    # Build the folder path relative to wherever this Python script is being run
    config_dir = Path.cwd() / "configs"

    # Create the folder on disk; 'exist_ok=True' prevents errors if it already exists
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
        pattern (str): The search rule (regular expression) describing the label
            to look for and what part of the line to capture.
        text (str): The full raw procedure text to search through.
        default (Optional[str]): The fallback text returned if the label is optional
            and missing from the document. Defaults to "N/A".
        required_error (Optional[str]): If provided, the function will stop and raise
            an error with this message when the label is missing or blank.

    Raises:
        ValueError: Triggered when `required_error` is set and the label is not found.

    Returns:
        str: The cleaned text value found next to the label, or the `default` fallback.
    """
    # Search line-by-line (MULTILINE) without worrying about upper/lowercase (IGNORECASE)
    match = re.search(pattern, text, re.MULTILINE | re.IGNORECASE)

    # If the label was found AND has actual text after it (not just blank spaces):
    # .group(1) pulls out only the text captured inside the parentheses '(...)'
    if match and match.group(1).strip():
        return match.group(1).strip()

    # If this field was marked as mandatory, stop the program and report the exact error
    if required_error:
        raise ValueError(required_error)

    # Otherwise, safely return the fallback value ("N/A")
    return default if default is not None else "N/A"


def parse_keywords(step_text: str, step_num: int) -> Dict[str, List[str]]:
    """Extracts keyword level tags (L1, L2, L3, L4+) from a single step's text.

    Note: This function does NOT invent keywords automatically. It reads existing
    `L#: [...]` lines from the text. Empty brackets like `L1: []` are allowed so
    programmers can fill them in later, but at least one `L#` tag must exist.

    Args:
        step_text (str): The raw text belonging to one individual step.
        step_num (int): The step's sequential number (used to write clear error messages).

    Raises:
        ValueError: Triggered if no `L#: [...]` level tag appears anywhere in the step.

    Returns:
        Dict[str, List[str]]: A numerically sorted dictionary mapping each level
            (e.g., "L1", "L2", "L4") to a list of cleaned, lowercase keyword strings.
    """
    # Temporary storage using integer keys (1, 2, 10) so we can sort numerically later
    raw_keywords: Dict[int, List[str]] = {}

    # Find every line formatted like 'L1: [word1, word2]' or 'L4: []'.
    # Group 1 captures the level number; Group 2 captures everything inside the brackets.
    kw_matches = re.findall(r"(?:^|\n)\s*L(\d+):\s*\[(.*?)\]", step_text, re.IGNORECASE)

    for level_num_str, kw_str in kw_matches:
        # Convert the text digits (e.g., "4") into a real integer (4)
        level_num = int(level_num_str)
        if level_num < 1:
            continue

        # Split comma-separated words, remove extra spaces, convert to lowercase,
        # and ignore blank entries caused by trailing commas or empty brackets '[]'
        parsed_list = [k.strip().lower() for k in kw_str.split(",") if k.strip()]

        # Save the level key even if parsed_list is empty ([]), preserving placeholders
        raw_keywords.setdefault(level_num, []).extend(parsed_list)

    # Stop and alert the user if the step had zero 'L#:' tags defined at all
    if not raw_keywords:
        raise ValueError(
            f"Keywords Missing! Step {step_num} must define at least one keyword "
            f"level tag (e.g., 'L1: []' or 'L1: [term1, term2]')."
        )

    # Sort levels numerically (so L2 comes before L10) and rebuild string keys ("L2", "L10")
    sorted_keywords: Dict[str, List[str]] = {
        f"L{lvl}": raw_keywords[lvl] for lvl in sorted(raw_keywords.keys())
    }
    return sorted_keywords


def parse_formatted_text_to_json(raw_text: str, doc_id: str) -> Optional[Path]:
    """Converts a formatted procedure text document into a validated JSON config file.

    Args:
        raw_text (str): The complete formatted procedure text containing metadata,
            sections, steps, optional rationales, and keyword level tags.
        doc_id (str): The tracking identifier used to name the output JSON file.
            Must end with 'doc_<number>' (e.g., 'APTT_doc_1').

    Raises:
        ValueError: Triggered if the input text is empty, `doc_id` does not end with
            'doc_#', a path security violation occurs, or any required element
            (Title, Section, Step, or Keyword level tag) is missing.

    Returns:
        Optional[Path]: The full file path to the newly saved `.json` file, or `None`
            if writing the file to disk fails.
    """
    # 1. Verify the input text isn't completely blank
    if not raw_text or not raw_text.strip():
        raise ValueError("Input Missing! Provided raw_text is empty.")

    # 2. Clean the doc_id so unsafe characters (like '/', '\', or spaces) become '_'
    safe_doc_id = re.sub(r"[^\w\-]", "_", doc_id.strip())

    # Enforce that every document ID ends with 'doc_<number>' for downstream tracking
    if not re.search(r"doc_\d+$", safe_doc_id, re.IGNORECASE):
        raise ValueError(
            f"Invalid doc_id '{doc_id}'! Identifier must end with 'doc_#' "
            f"(e.g., 'procedure_doc_1')."
        )

    # 3. Build the final destination path and verify it cannot escape the 'configs' folder
    config_dir = create_configs_directory()
    output_filepath = (config_dir / f"{safe_doc_id}.json").resolve()

    if not output_filepath.is_relative_to(config_dir.resolve()):
        raise ValueError("Security Violation: Invalid file destination path.")

    # 4. Extract top-level header fields (Title is mandatory; others default to "N/A")
    title = extract_metadata_field(
        r"^Title:\s*(.+)",
        raw_text,
        required_error="Title Missing! Document must include a 'Title: <text>' line."
    )
    summary = extract_metadata_field(r"^Summary:\s*(.+)", raw_text, default="N/A")
    citations = extract_metadata_field(r"^Citations:\s*(.+)", raw_text, default="N/A")
    version = extract_metadata_field(r"^Version:\s*(.+)", raw_text, default="N/A")

    # 5. Slice the document into sections wherever 'Section <number>:' starts a line.
    # Slicing [1:] skips item 0 (which is just the top Title/Summary header block).
    section_blocks = re.split(r"(?:^|\n)Section\s*\d+:\s*", raw_text, flags=re.IGNORECASE)[1:]

    if not section_blocks:
        raise ValueError(
            "Section Missing! Document must contain at least one 'Section <number>: <title>' header."
        )

    # Master list that will hold all completed section dictionaries
    sections: List[Dict[str, Any]] = []

    # Tracks a continuous global step number (1, 2, 3...) across the entire document
    step_counter = 1

    # 6. Process each section block one by one
    for sec_idx, block in enumerate(section_blocks, start=1):
        lines = block.strip().split("\n")

        # The very first line after 'Section #:' is the section's title
        section_title = lines[0].strip() if lines else ""

        if not section_title:
            raise ValueError(
                f"Section Title Missing! Section {sec_idx} header has no title text."
            )

        # Join all remaining lines in this section and split them wherever 'Step <number>:' appears
        body_text = "\n".join(lines[1:])
        step_blocks = re.split(r"(?:^|\n)Step\s*\d+:\s*", body_text, flags=re.IGNORECASE)[1:]

        if not step_blocks:
            raise ValueError(
                f"Step Missing! Section '{section_title}' must contain at least one "
                f"'Step <number>: <description>'."
            )

        # List holding all parsed step dictionaries for the current section only
        steps: List[Dict[str, Any]] = []

        # 7. Process each individual step inside the current section
        for s_block in step_blocks:
            s_lines = s_block.strip().split("\n")

            # The first line right after 'Step #:' is the instruction description
            step_desc = s_lines[0].strip() if s_lines else ""

            if not step_desc:
                raise ValueError(
                    f"Step Description Missing! Step {step_counter} in section "
                    f"'{section_title}' has no description text."
                )

            # Look for an optional 'Rationale:' line inside this step; default to "N/A"
            rationale_match = re.search(r"(?:^|\n)\s*Rationale:\s*(.+)", s_block, re.IGNORECASE)
            rationale = rationale_match.group(1).strip() if rationale_match else "N/A"

            # Extract L1, L2, L3, L4+ keyword lists (raises an error if no L# tags exist)
            step_keywords = parse_keywords(s_block, step_counter)

            # Package this step's data and increment the global step ID counter
            steps.append({
                "step_id": step_counter,
                "desc": step_desc,
                "rationale": rationale,
                "keywords": step_keywords
            })
            step_counter += 1

        # Attach the finished list of steps to its parent section
        sections.append({
            "section_title": section_title,
            "steps": steps
        })

    # 8. Assemble the complete Python dictionary matching our target JSON schema
    config_data = {
        "doc_id": safe_doc_id,
        "title": title,
        "summary": summary,
        "citations": citations,
        "version": version,
        "sections": sections
    }

    # 9. Write the dictionary to disk as a formatted, human-readable JSON file
    try:
        with open(output_filepath, "w", encoding="utf-8") as f:
            json.dump(config_data, f, indent=4)
        print(f"[JSON BUILDER] Configuration successfully written to: {output_filepath}")
        return output_filepath
    except (OSError, TypeError) as err:
        print(f"[JSON BUILDER ERROR] Failed to write configuration file: {err}")
        return None


# Runs only when this file is executed directly (ignored when imported by another script)
if __name__ == "__main__":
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

    parse_formatted_text_to_json(sample_text, "APTT_doc_1")