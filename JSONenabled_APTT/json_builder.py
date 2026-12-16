# /* *************************************************
#        MODULE OVERVIEW & IMPORTS
#
#        @note: 786 JSON Config Builder module for procedure templates.
#        Reads a formatted procedure `.txt` file whose name ends with
#        `_doc_<number>` (supporting multi-digit tracking numbers into
#        the thousands), validates all required sections, steps, and
#        keyword level tags, and atomically writes a matching
#        `<filename>.json` file inside the local `configs/` folder.
#
#        Standard Library Imports:
#        - json: Converts Python dictionaries into formatted JSON text.
#        - os: Provides low-level OS file operations (`fsync` to flush
#          data to physical disk and `replace` for atomic file swaps).
#        - pathlib.Path: Safe, cross-platform object-oriented file paths.
#        - re: Regular expressions for structured text/tag parsing.
#        - sys: Accesses command-line arguments (`sys.argv`) and exits
#          cleanly with status codes (`sys.exit`).
#        - tempfile: Creates unique temporary files safely inside the
#          target directory for atomic writes.
#        - typing: Static type hints (`Any`, `Dict`, `List`, `Optional`)
#          for code clarity and tooling checks.
#
#        Environment Variables:
#        - None required. This script does not read or rely on any
#          environment variables; it operates strictly relative to the
#          current working directory (`Path.cwd()`).
# - ************************************************* */
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Any, Dict, List, Optional

# /* *************************************************
#        COMPILED REGEX CONSTANTS & CONFIGURATION
#
#        @var DOC_SUFFIX_PATTERN (re.Pattern): Matches filenames ending
#             strictly with `_doc_<digits>` (case-insensitive). Uses `\Z`
#             instead of `$` so trailing newlines cannot sneak past validation.
#        @var SECTION_SPLIT_PATTERN (re.Pattern): Splits raw document text
#             on headers like `Section 1:` at the start of text (`\A`) or
#             after a newline (`\n`).
#        @var STEP_SPLIT_PATTERN (re.Pattern): Splits a section body on
#             headers like `Step 1:` at the start of text or after a newline.
#        @var RATIONALE_PATTERN (re.Pattern): Captures optional `Rationale:`
#             text for a single step.
#        @var KEYWORD_TAG_PATTERN (re.Pattern): Captures keyword tags such
#             as `L1: [term1, term2]`. Forbids nested brackets and newlines
#             (`[^\[\]\r\n]*`) to prevent runaway matching / ReDoS backtracking.
#        @var CONFIGS_DIR_NAME (str): Name of the local output folder
#             ("configs") where generated `.json` rubrics are saved.
# - ************************************************* */
DOC_SUFFIX_PATTERN = re.compile(r"_doc_\d+\Z", re.IGNORECASE)
SECTION_SPLIT_PATTERN = re.compile(r"(?:\A|\n)Section\s*\d+:\s*", re.IGNORECASE)
STEP_SPLIT_PATTERN = re.compile(r"(?:\A|\n)Step\s*\d+:\s*", re.IGNORECASE)
RATIONALE_PATTERN = re.compile(r"(?:\A|\n)\s*Rationale:\s*(.+)", re.IGNORECASE)
KEYWORD_TAG_PATTERN = re.compile(r"(?:\A|\n)\s*L(\d+):\s*\[([^\[\]\r\n]*)\]", re.IGNORECASE)
CONFIGS_DIR_NAME = "configs"


# /* *************************************************
#        CREATE CONFIGS DIRECTORY
#
#        @return Path: Resolved path pointing to the verified `configs/` folder.
#        @raises ValueError: If `configs` is a symlink pointing outside the
#                current working directory or resolves to an unsafe path.
#        @raises OSError: If the directory cannot be created due to disk or
#                permission errors.
#        @note: Finds or creates the local `configs` folder safely inside
#        the working directory.
#        Security Safeguards:
#        1) Symlink Escape Prevention: Checks `raw_config_dir.is_symlink()`
#           and resolves its real destination (`resolve()`). If the symlink
#           points anywhere outside `cwd_resolved`, execution stops immediately.
#        2) Path Containment Check: Confirms `config_dir.is_relative_to(cwd_resolved)`
#           before creating the folder, blocking directory traversal tricks.
# - ************************************************* */
def create_configs_directory() -> Path:
    cwd_resolved = Path.cwd().resolve()
    raw_config_dir = Path.cwd() / CONFIGS_DIR_NAME

    if raw_config_dir.is_symlink():
        resolved_link = raw_config_dir.resolve()
        if not resolved_link.is_relative_to(cwd_resolved):
            raise ValueError("Security Violation: `configs` symlink points outside working directory.")

    config_dir = (cwd_resolved / CONFIGS_DIR_NAME).resolve()
    if not config_dir.is_relative_to(cwd_resolved):
        raise ValueError("Security Violation: Invalid `configs` directory path.")

    config_dir.mkdir(parents=True, exist_ok=True)
    return config_dir


# /* *************************************************
#        EXTRACT METADATA FIELD
#
#        @param pattern (str): Regex pattern matching a top-level label and
#               capturing its value in group(1) (e.g., `r"^Title:\s*(.+)"`).
#        @param text (str): Full raw procedure text to search through.
#        @param default (Optional[str]): Fallback text if the label is
#               optional and missing (defaults to "N/A").
#        @param required_error (Optional[str]): Error message raised if a
#               mandatory label is missing or blank.
#        @return str: Cleaned text value found next to the label, or `default`.
#        @raises ValueError: When `required_error` is provided and the field
#                is missing or empty.
#        @note: Searches the document for a single top-level metadata line
#        such as Title, Summary, Citations, or Version. Using `re.MULTILINE`
#        lets `^` match the start of every line, while `re.IGNORECASE` lets
#        labels like `title:` or `TITLE:` work smoothly for the user.
# - ************************************************* */
def extract_metadata_field(
    pattern: str,
    text: str,
    default: Optional[str] = "N/A",
    required_error: Optional[str] = None,
) -> str:
    match = re.search(pattern, text, re.MULTILINE | re.IGNORECASE)

    if match and match.group(1).strip():
        return match.group(1).strip()

    if required_error:
        raise ValueError(required_error)

    return default if default is not None else "N/A"


# /* *************************************************
#        PARSE KEYWORDS
#
#        @param step_text (str): Raw text belonging to one individual step.
#        @param step_num (int): Sequential step number used for clear error
#               messages if tags are missing.
#        @return Dict[str, List[str]]: Numerically sorted dictionary mapping
#                each level (e.g., "L1", "L2", "L4") to a list of cleaned,
#                lowercase keywords.
#        @raises ValueError: If no valid `L#: [...]` tag appears in the step.
#        @note: Extracts scalable keyword level tags (`L1`, `L2`, `L3`, `L4+`)
#        from a step. Allows empty brackets (`L1: []`) so authors can fill in
#        keywords later. Sorting keys as integers (`int`) ensures `L10` comes
#        after `L2` instead of alphabetically between `L1` and `L2`.
#        Variables:
#        - raw_keywords: Temporary dict keyed by integer level number.
#        - kw_matches: All `(level_num_str, kw_str)` pairs found by regex.
#        - parsed_list: Lowercased, whitespace-trimmed terms split on commas.
# - ************************************************* */
def parse_keywords(step_text: str, step_num: int) -> Dict[str, List[str]]:
    raw_keywords: Dict[int, List[str]] = {}
    kw_matches = KEYWORD_TAG_PATTERN.findall(step_text)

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

    return {
        f"L{lvl}": raw_keywords[lvl] for lvl in sorted(raw_keywords.keys())
    }


# /* *************************************************
#        PARSE STEP BLOCK (INTERNAL HELPER)
#
#        @param step_block (str): Raw text slice for a single `Step #:` entry.
#        @param step_num (int): Global sequential ID assigned to this step.
#        @param section_title (str): Parent section name for error context.
#        @return Dict[str, Any]: Structured step dictionary with keys
#                `step_id`, `desc`, `rationale`, and `keywords`.
#        @raises ValueError: If the step description or keyword tag is missing.
#        @note: Keeps parsing modular and flat by isolating single-step
#        validation: line 0 becomes the step description, optional `Rationale:`
#        defaults to "N/A", and `parse_keywords()` extracts L1/L2/L3+ tags.
# - ************************************************* */
def _parse_step_block(step_block: str, step_num: int, section_title: str) -> Dict[str, Any]:
    lines = step_block.strip().split("\n")
    step_desc = lines[0].strip() if lines else ""

    if not step_desc:
        raise ValueError(
            f"Step Description Missing! Step {step_num} in section "
            f"'{section_title}' has no description text."
        )

    rationale_match = RATIONALE_PATTERN.search(step_block)
    rationale = rationale_match.group(1).strip() if rationale_match else "N/A"
    step_keywords = parse_keywords(step_block, step_num)

    return {
        "step_id": step_num,
        "desc": step_desc,
        "rationale": rationale,
        "keywords": step_keywords,
    }


# /* *************************************************
#        PARSE SECTION BLOCK (INTERNAL HELPER)
#
#        @param section_block (str): Raw text slice for one `Section #:` block.
#        @param section_index (int): 1-based section index for error reporting.
#        @param starting_step_num (int): Next sequential global step ID to use.
#        @return tuple[Dict[str, Any], int]: `(section_dict, next_step_num)`
#                where `section_dict` holds `section_title` and `steps`.
#        @raises ValueError: If the section title or any child step is missing.
#        @note: Extracts the section header from the first line, splits the
#        remaining body into step blocks via `STEP_SPLIT_PATTERN` (skipping
#        index `[0]` before the first step), and delegates each step to
#        `_parse_step_block()` while advancing the step counter continuously.
# - ************************************************* */
def _parse_section_block(
    section_block: str,
    section_index: int,
    starting_step_num: int,
) -> tuple[Dict[str, Any], int]:
    lines = section_block.strip().split("\n")
    section_title = lines[0].strip() if lines else ""

    if not section_title:
        raise ValueError(
            f"Section Title Missing! Section {section_index} header has no title text."
        )

    body_text = "\n".join(lines[1:])
    step_blocks = STEP_SPLIT_PATTERN.split(body_text)[1:]

    if not step_blocks:
        raise ValueError(
            f"Step Missing! Section '{section_title}' must contain at least one "
            f"'Step <number>: <description>'."
        )

    steps: List[Dict[str, Any]] = []
    current_step_num = starting_step_num

    for s_block in step_blocks:
        steps.append(_parse_step_block(s_block, current_step_num, section_title))
        current_step_num += 1

    section_data = {
        "section_title": section_title,
        "steps": steps,
    }
    return section_data, current_step_num


# /* *************************************************
#        ATOMIC WRITE JSON (INTERNAL HELPER)
#
#        @param output_filepath (Path): Final destination `.json` path inside
#               `configs/`.
#        @param config_data (Dict[str, Any]): Validated rubric dictionary to save.
#        @return None
#        @raises OSError | TypeError: If writing or serializing JSON fails.
#        @note: Prevents half-written or corrupted `.json` files if the program
#        crashes, loses power, or hits a disk error mid-write.
#        How It Works:
#        1) Writes the entire JSON payload to a hidden temporary file in the
#           same folder (`configs/.<stem>_<random>.tmp`).
#        2) Flushes Python buffers and calls `os.fsync()` so the OS writes
#           all bytes safely to physical storage.
#        3) Swaps the temporary file into place with `os.replace()`, which is
#           an atomic filesystem operation—readers see either the complete old
#           file or the complete new file, never a broken partial file.
#        4) If anything fails, the `except` block deletes the leftover `.tmp`
#           file before re-raising the error.
# - ************************************************* */
def _atomic_write_json(output_filepath: Path, config_data: Dict[str, Any]) -> None:
    parent_dir = output_filepath.parent
    tmp_path: Optional[Path] = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=parent_dir,
            prefix=f".{output_filepath.stem}_",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            json.dump(config_data, tmp_file, indent=4)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())

        os.replace(tmp_path, output_filepath)
    except Exception:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise


# /* *************************************************
#        PARSE FORMATTED TEXT TO JSON
#
#        @param raw_text (str): Complete formatted procedure text content.
#        @param doc_id (str): Tracking identifier matching the source filename
#               stem. Must end with `_doc_<number>` (e.g., `APTT_doc_1042`).
#        @return Optional[Path]: Resolved path to the written `.json` file on
#                success, or `None` if a disk I/O / JSON serialization error
#                occurs during writing.
#        @raises ValueError: If text is empty, `doc_id` lacks `_doc_<digits>`,
#                a path security check fails, or required tags are missing.
#        @note: Central orchestrator that turns raw procedure text into a
#        validated JSON rubric file in `configs/`.
#        Security Safeguards:
#        1) Filename Sanitization: Strips unsafe characters using
#           `re.sub(r"[^\w\-]", "_", ...)` so only letters, numbers, `_`, and
#           `-` remain (blocking slashes, spaces, and path traversal symbols).
#        2) Tracking Suffix Enforcement: Requires `_doc_<digits>` at the very
#           end (`\Z`).
#        3) Destination Containment: Resolves `output_filepath` and confirms
#           `output_filepath.is_relative_to(config_dir)` before writing.
#        4) Atomic Write: Saves via `_atomic_write_json()`.
# - ************************************************* */
def parse_formatted_text_to_json(raw_text: str, doc_id: str) -> Optional[Path]:
    if not raw_text or not raw_text.strip():
        raise ValueError("Input Missing! Provided text document is empty.")

    safe_doc_id = re.sub(r"[^\w\-]", "_", doc_id.strip())
    if not DOC_SUFFIX_PATTERN.search(safe_doc_id):
        raise ValueError(
            f"Invalid Filename/ID '{doc_id}'! Name must end with '_doc_###' "
            f"(e.g., 'procedure_doc_1' or 'procedure_doc_1042')."
        )

    config_dir = create_configs_directory()
    output_filepath = (config_dir / f"{safe_doc_id}.json").resolve()

    if not output_filepath.is_relative_to(config_dir):
        raise ValueError("Security Violation: Invalid file destination path.")

    title = extract_metadata_field(
        r"^Title:\s*(.+)",
        raw_text,
        required_error="Title Missing! Document must include a 'Title: <text>' line.",
    )
    summary = extract_metadata_field(r"^Summary:\s*(.+)", raw_text, default="N/A")
    citations = extract_metadata_field(r"^Citations:\s*(.+)", raw_text, default="N/A")
    version = extract_metadata_field(r"^Version:\s*(.+)", raw_text, default="N/A")

    section_blocks = SECTION_SPLIT_PATTERN.split(raw_text)[1:]
    if not section_blocks:
        raise ValueError(
            "Section Missing! Document must contain at least one 'Section <number>: <title>' header."
        )

    sections: List[Dict[str, Any]] = []
    step_counter = 1

    for sec_idx, block in enumerate(section_blocks, start=1):
        section_data, step_counter = _parse_section_block(block, sec_idx, step_counter)
        sections.append(section_data)

    config_data = {
        "doc_id": safe_doc_id,
        "title": title,
        "summary": summary,
        "citations": citations,
        "version": version,
        "sections": sections,
    }

    try:
        _atomic_write_json(output_filepath, config_data)
        print(f"[JSON BUILDER] Configuration successfully written to: {output_filepath}")
        return output_filepath
    except (OSError, TypeError) as err:
        print(f"[ERROR] Failed to write JSON file to disk: {err}")
        return None


# /* *************************************************
#        PROCESS TEXT FILE
#
#        @param filepath_str (str): Path to the input `.txt` file (quotes and
#               surrounding whitespace are stripped automatically).
#        @return Optional[Path]: Path to the generated `<stem>.json` file in
#                `configs/`, or `None` if writing the JSON output fails.
#        @raises FileNotFoundError: If the path does not exist or is not a file.
#        @raises ValueError: If input is empty, not a `.txt` file, not valid
#                UTF-8 text, or fails procedure validation.
#        @raises OSError: If the file cannot be read due to permissions.
#        @note: Entry point for converting a real `.txt` file on disk.
#        Normalizes Windows (`\r\n`) and old Mac (`\r`) line endings to Unix
#        `\n` so regex parsing behaves identically on every operating system.
# - ************************************************* */
def process_text_file(filepath_str: str) -> Optional[Path]:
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

    doc_stem = input_path.stem

    try:
        raw_text = (
            input_path.read_text(encoding="utf-8")
            .replace("\r\n", "\n")
            .replace("\r", "\n")
        )
    except UnicodeDecodeError as err:
        raise ValueError(f"File encoding error (expected UTF-8 text): {err}") from err

    return parse_formatted_text_to_json(raw_text, doc_stem)


# /* *************************************************
#        PROMPT USER (INTERNAL HELPER)
#
#        @param prompt_text (str): Message displayed to the user in the terminal.
#        @return Optional[str]: Text typed by the user, or `None` if input stream
#                closes unexpectedly (`EOFError`).
#        @note: Safely wraps Python's built-in `input()` so running this script
#        in automated/non-interactive terminals (where stdin is closed) exits
#        gracefully instead of crashing with an unhandled EOFError traceback.
# - ************************************************* */
def _prompt_user(prompt_text: str) -> Optional[str]:
    try:
        return input(prompt_text)
    except EOFError:
        return None


# /* *************************************************
#        MAIN CLI ENTRY POINT
#
#        @return int (via sys.exit): 0 on clean exit/no input, 1 on error.
#        @note: Runs only when executed directly (`python json_builder.py ...`).
#        - If a file path is provided as a command-line argument (`sys.argv[1]`),
#          it uses that file directly.
#        - Otherwise, it prompts the user interactively via `_prompt_user()`.
#        - Catches expected file, validation, and OS errors to print a clean
#          human-readable message and exit with status code 1.
# - ************************************************* */
if __name__ == "__main__":
    if len(sys.argv) > 1:
        target_file = sys.argv[1]
    else:
        entered_file = _prompt_user(
            "Enter path to the formatted text file (must end in _doc_###.txt): "
        )
        if entered_file is None:
            print("\n[JSON BUILDER] No input provided. Exiting.")
            sys.exit(0)
        target_file = entered_file.strip()

    try:
        process_text_file(target_file)
    except (FileNotFoundError, ValueError, OSError) as error:
        print(f"\n[ERROR] Could not process document: {error}")
        sys.exit(1)