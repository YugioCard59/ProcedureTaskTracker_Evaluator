# /* *************************************************
#        MODULE IMPORTS & APPLICATION SETUP
#
#        @note: Loads FastAPI web server utilities, Pydantic data
#        validation, async/threading helpers, cryptographic token
#        generation (secrets), path security tools, and the local
#        clinical skills evaluation engine.
# - ************************************************* */
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Query
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel
import asyncio
import json
import os
import secrets
import threading
from datetime import datetime
from pathlib import Path
import re

from skills_engine import (
    NURSING_INITIAL_PROMPT,
    ProcedureStepEvaluator,
    ReportGenerator,
    SkillsAssessmentEngine,
    UtteranceEntry,
    VADAudioTranscriber,
    format_skill_display_name,
    validate_no_empty_keywords,
)

# /* *************************************************
#        GLOBAL STATE, SECURITY CONSTANTS & LOCKS
#
#        @note:
#        - app: The main FastAPI web server instance that listens for
#          browser requests (GET, POST, and WebSocket).
#        - DEFAULT_CONFIG_ENV_VAR ("SKILLS_RUBRIC_CONFIG"): An optional
#          operating system environment variable. If set before running
#          the server (e.g., export SKILLS_RUBRIC_CONFIG=iv_start.json),
#          the server uses that file as the default skill rubric instead
#          of picking the first file alphabetically.
#        - CONFIGS_DIR_NAME ("configs"): The folder name in the current
#          working directory where all skill rubric .json files live.
#        - ALLOWED_ORIGINS: Strict allowlist of trusted browser origins
#          ("http://127.0.0.1:8000" and "http://localhost:8000").
#          Browsers automatically attach an "Origin" header to cross-origin
#          requests and WebSocket handshakes. Checking this header prevents
#          Cross-Site Request Forgery (CSRF) and Cross-Site WebSocket
#          Hijacking (CSWSH), where a malicious website opened in another
#          tab tries to secretly trigger your microphone or change settings.
#        - latest_report_path & latest_report_token: Stores the most
#          recently generated HTML report path alongside a one-time,
#          cryptographically random URL token (secrets.token_urlsafe(16)).
#          Even if the server is still active on a shared computer,
#          GET /report-view requires the exact matching ?token=... query
#          parameter using constant-time comparison (secrets.compare_digest),
#          blocking unauthorized local users or browser tabs from reading
#          someone else's evaluation results.
#        - selected_config_path: Remembers which rubric .json file the user
#          picked in the dropdown (updated via POST /select-skill).
#        - _assessment_lock: An asyncio.Lock ensuring only one live
#          microphone assessment can run at a time. If a second tab tries
#          to start while a session is active, it is rejected immediately
#          instead of colliding over the hardware microphone or overwriting
#          active session state.
#        - _shutdown_started & _shutdown_lock: Thread-safe guard ensuring
#          the server only triggers its auto-exit timer once when stopped.
# - ************************************************* */
app = FastAPI(title="Clinical Skills Assessment Server")

DEFAULT_CONFIG_ENV_VAR = "SKILLS_RUBRIC_CONFIG"
CONFIGS_DIR_NAME = "configs"
ALLOWED_ORIGINS = {
    "http://127.0.0.1:8000",
    "http://localhost:8000",
}

# Store active skill selection, latest report path, and report access token on the server
latest_report_path: Path | None = None
latest_report_token: str | None = None
selected_config_path: Path | None = None
_assessment_lock = asyncio.Lock()
_shutdown_started = False
_shutdown_lock = threading.Lock()


# /* *************************************************
#        SKILL SELECTION REQUEST MODEL
#
#        @param skill_id (str): Filename of the chosen rubric (e.g., "hand_hygiene.json")
#        @note: Used by FastAPI when the browser sends a POST request to
#        /select-skill. Pydantic automatically checks that the incoming JSON
#        body contains a valid string field named "skill_id".
# - ************************************************* */
class SkillSelectionRequest(BaseModel):
    skill_id: str


# /* *************************************************
#        VALIDATE RUBRIC PAYLOAD
#
#        @param data (object): Parsed JSON content loaded from a file
#        @return bool: True if the JSON is a valid skill rubric with steps
#                      and non-empty keywords; False otherwise
#        @note: Tests a single JSON dictionary by passing it into a preview
#        instance of SkillsAssessmentEngine and checking that at least one
#        procedure step exists and no keyword list is empty.
# - ************************************************* */
def _is_valid_rubric_payload(data: object) -> bool:
    """Checks whether parsed JSON has valid procedure steps and non-empty keywords."""
    if not isinstance(data, dict):
        return False
    try:
        preview = SkillsAssessmentEngine(config_data=data)
        if not preview.procedure_steps:
            return False
        validate_no_empty_keywords(preview.procedure_steps)
        return True
    except Exception:
        return False


# /* *************************************************
#        GET CONFIGS DIRECTORIES
#
#        @return list[Path]: A list containing the resolved path to ./configs
#                            if it exists in the current working directory,
#                            or an empty list [] if missing
#        @note: Looks strictly inside the current working directory (Path.cwd())
#        for the folder specified by CONFIGS_DIR_NAME ("configs").
# - ************************************************* */
def _get_configs_directories() -> list[Path]:
    """Returns the configs/ directory in the current working directory if it exists."""
    candidate_dir = (Path.cwd().resolve() / CONFIGS_DIR_NAME).resolve()
    return [candidate_dir] if candidate_dir.is_dir() else []


# /* *************************************************
#        DISCOVER SKILL RUBRICS
#
#        @return list[dict[str, str]]: List of skill objects, each containing
#                "id" (exact filename, e.g., "iv_care.json") and
#                "label" (clean display name without .json, e.g., "Iv Care")
#        @raises FileNotFoundError: If the configs/ folder does not exist
#        @note: Scans configs/*.json, ignores non-.json files (such as .md),
#        verifies each file stays inside configs/ (preventing symlink escapes),
#        validates its rubric structure, and builds the dropdown list.
# - ************************************************* */
def discover_skill_rubrics() -> list[dict[str, str]]:
    """Reads only .json rubric files inside the configs/ directory."""
    configs_dirs = _get_configs_directories()
    if not configs_dirs:
        raise FileNotFoundError(
            f"Required '{CONFIGS_DIR_NAME}/' directory not found in current working directory."
        )

    seen_files: set[Path] = set()
    skills: list[dict[str, str]] = []

    for configs_dir in configs_dirs:
        # scans configs/*.json
        for candidate in sorted(configs_dir.glob("*.json")):
            resolved = candidate.resolve()
            if resolved.parent != configs_dir or resolved in seen_files or not resolved.is_file():
                continue
            if resolved.suffix.lower() != ".json":
                continue
            seen_files.add(resolved)
            try:
                with resolved.open("r", encoding="utf-8") as handle:
                    parsed = json.load(handle)
                if _is_valid_rubric_payload(parsed):
                    skills.append({
                        "id": resolved.name,
                        "label": format_skill_display_name(resolved),
                    })
            except Exception:
                continue

    return skills


# /* *************************************************
#        RESOLVE ALLOWED SKILL PATH
#
#        @param skill_id (str): Filename requested by the user or environment
#        @return Path | None: Resolved Path inside configs/ if valid and safe;
#                             None if invalid, missing, or outside configs/
#        @note: Validates user-supplied skill_id and prevents directory
#        traversal (e.g., "../secret.json") or symlink escapes using .resolve()
#        and checking that candidate.parent == configs_dir.
# - ************************************************* */
def _resolve_allowed_skill_path(skill_id: str) -> Path | None:
    """Resolves skill_id strictly to a matching .json file inside configs/."""
    clean_name = Path(str(skill_id or "")).name
    if not clean_name or clean_name != str(skill_id).strip() or not clean_name.lower().endswith(".json"):
        return None

    for configs_dir in _get_configs_directories():
        candidate = (configs_dir / clean_name).resolve()
        if candidate.parent == configs_dir and candidate.is_file() and candidate.suffix.lower() == ".json":
            try:
                with candidate.open("r", encoding="utf-8") as handle:
                    parsed = json.load(handle)
                if _is_valid_rubric_payload(parsed):
                    return candidate
            except Exception:
                continue

    return None


# /* *************************************************
#        SAFE JSON RUBRIC FILE READER
#
#        @param file_path (Path): Resolved path to a .json rubric inside configs/
#        @return dict: Parsed and validated rubric dictionary
#        @raises ValueError: If the file cannot be read, contains corrupted JSON
#                            (JSONDecodeError), or fails rubric validation
#        @note: Security fix for unhandled JSONDecodeError / OSError. If a
#        selected rubric file is modified or corrupted on disk between selection
#        and assessment start, this helper catches low-level file/JSON parser
#        exceptions and raises a clean, sanitized ValueError without leaking
#        internal OS directory paths to the browser UI.
# - ************************************************* */
def _read_and_validate_rubric_file(file_path: Path) -> dict:
    """Safely reads and validates a JSON rubric file without leaking internal paths."""
    try:
        with file_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("The selected skill rubric file is unreadable or contains invalid JSON.") from exc

    if not _is_valid_rubric_payload(data):
        raise ValueError("The selected skill rubric file failed structure validation.")

    return data


# /* *************************************************
#        LOAD CONFIGURED RUBRIC
#
#        @return dict: Parsed and validated rubric dictionary ready for evaluation
#        @raises FileNotFoundError: If configs/ or valid .json rubrics are missing
#        @raises ValueError: If the chosen rubric file is corrupted or invalid
#        @note: Determines which skill rubric to run in priority order:
#        1) selected_config_path chosen by the user in the UI dropdown
#        2) SKILLS_RUBRIC_CONFIG environment variable (if set)
#        3) The first valid .json rubric discovered in configs/
#        Uses _read_and_validate_rubric_file() at every step so corrupted JSON
#        files never raise raw JSONDecodeError traces to the client.
# - ************************************************* */
def load_configured_rubric() -> dict:
    """Loads and validates only the chosen .json rubric file from configs/."""
    global selected_config_path

    if not _get_configs_directories():
        raise FileNotFoundError(
            f"Required '{CONFIGS_DIR_NAME}/' directory not found in current working directory."
        )

    if selected_config_path and selected_config_path.is_file() and selected_config_path.suffix.lower() == ".json":
        return _read_and_validate_rubric_file(selected_config_path)

    env_target = os.environ.get(DEFAULT_CONFIG_ENV_VAR, "").strip()
    if env_target:
        resolved_env = _resolve_allowed_skill_path(env_target)
        if resolved_env:
            data = _read_and_validate_rubric_file(resolved_env)
            selected_config_path = resolved_env
            return data

    # scans configs/*.json
    available_skills = discover_skill_rubrics()
    if not available_skills:
        raise FileNotFoundError(
            f"No valid .json skill rubrics were found in '{CONFIGS_DIR_NAME}/'."
        )

    # validates user-supplied skill_id and prevents symlink escapes using .resolve()
    default_path = _resolve_allowed_skill_path(available_skills[0]["id"])
    if not default_path:
        raise FileNotFoundError(f"Unable to resolve default skill rubric in '{CONFIGS_DIR_NAME}/'.")

    data = _read_and_validate_rubric_file(default_path)
    selected_config_path = default_path
    return data


# /* *************************************************
#        SCHEDULE SERVER SHUTDOWN
#
#        @param delay_seconds (float): Seconds to wait before terminating
#                                      (default 0.8s so final WS message sends)
#        @return None
#        @note: Uses a thread-safe lock (_shutdown_lock) and background timer
#        to call os._exit(0) after the assessment finishes, freeing RAM and CPU
#        instead of leaving Uvicorn idling in the background. Because
#        auto_open=True already opens the local file:// report directly in
#        the browser before shutdown, the report remains viewable even after
#        the FastAPI server closes.
# - ************************************************* */
def schedule_server_shutdown(delay_seconds: float = 0.8) -> None:
    """Stops the Uvicorn server process cleanly after the final response is sent."""
    global _shutdown_started
    with _shutdown_lock:
        if _shutdown_started:
            return
        _shutdown_started = True

    def _exit_process() -> None:
        os._exit(0)

    timer = threading.Timer(delay_seconds, _exit_process)
    timer.daemon = True
    timer.start()


# /* *************************************************
#        SAFE WEBSOCKET SEND
#
#        @param websocket (WebSocket): Active client WebSocket connection
#        @param payload (dict): JSON-serializable message dictionary
#        @return bool: True if delivered successfully; False if disconnected
#        @note: Serializes payload to JSON and sends it over WebSocket,
#        catching WebSocketDisconnect and RuntimeError so dropped connections
#        do not raise unhandled exceptions.
# - ************************************************* */
async def safe_ws_send(websocket: WebSocket, payload: dict) -> bool:
    """Sends JSON over WebSocket if still connected."""
    try:
        await websocket.send_text(json.dumps(payload))
        return True
    except (WebSocketDisconnect, RuntimeError):
        return False


# /* *************************************************
#        FRONTEND HTML & JAVASCRIPT TEMPLATE
#
#        @note: HTML Frontend served directly by FastAPI on GET /
#        (hides file formats/paths and raw speech-to-text from the user).
#        - Renders a single-page UI to choose a skill and start/stop assessment.
#        - JS loadSkills() triggers GET /skills on page load to populate the dropdown.
#        - JS chooseSkill(skillId) triggers POST /select-skill when the user picks
#          an option from the dropdown.
#        - JS toggleSession() opens a WebSocket (/ws-assessment) to stream audio
#          evaluation. Upon completion, Python opens the report directly via
#          auto_open=True, and if a tokenized report_url is also provided while
#          the server is still shutting down, it uses that authenticated URL.
# - ************************************************* */
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>786 Clinical Skills Assessment Portal</title>
    <style>
        body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #f8fafc; color: #1e293b; margin: 0; padding: 40px; display: flex; justify-content: center; }
        .card { background: white; padding: 40px; border-radius: 16px; box-shadow: 0 10px 25px -5px rgba(0,0,0,0.1); width: 100%; max-width: 640px; text-align: center; }
        h1 { color: #0f172a; font-size: 1.5rem; margin-bottom: 8px; }
        p { color: #64748b; font-size: 0.95rem; margin-bottom: 20px; }
        .chooser-trigger { background: #eef2ff; color: #1e3a8a; border: 1px solid #bfdbfe; padding: 11px 18px; font-size: 0.95rem; font-weight: 600; border-radius: 8px; cursor: pointer; margin-bottom: 14px; }
        .chooser-trigger:hover { background: #dbeafe; }
        .skill-picker-panel { display: none; background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px; margin-bottom: 20px; text-align: left; }
        .skill-picker-panel.open { display: block; }
        select { width: 100%; padding: 9px 10px; border: 1px solid #cbd5e1; border-radius: 6px; font-size: 0.9rem; background: white; }
        .selected-skill-badge { font-size: 0.88rem; font-weight: 600; color: #0f172a; margin-bottom: 16px; }
        .btn { background: #2563eb; color: white; border: none; padding: 14px 28px; font-size: 1rem; font-weight: 600; border-radius: 8px; cursor: pointer; transition: background 0.2s; }
        .btn:hover { background: #1d4ed8; }
        .btn.stop { background: #dc2626; }
        .btn.stop:hover { background: #b91c1c; }
        #status { margin-top: 20px; font-weight: 500; font-family: monospace; color: #475569; }
    </style>
</head>
<body>
    <div class="card">
        <h1>All Skills Evaluation</h1>
        <p>Click start, perform your procedure out loud into your laptop microphone, state <strong>"Next"</strong> between steps, and say <strong>"Stop Program"</strong> when finished.</p>

        <button type="button" class="chooser-trigger" onclick="toggleSkillPicker()">Choose which skills to test on</button>

        <div id="skillPickerPanel" class="skill-picker-panel">
            <div style="font-size: 0.85rem; font-weight: 600; color: #334155; margin-bottom: 8px;">Select a Skill</div>
            <select id="skillDropdown" aria-label="Choose a skill" onchange="chooseSkill(this.value)">
                <option value="">Loading available skills...</option>
            </select>
        </div>

        <div id="selectedSkillLabel" class="selected-skill-badge">Selected Skill: None</div>

        <button id="toggleBtn" class="btn" onclick="toggleSession()">Start Assessment</button>
        <div id="status">Status: Idle</div>
    </div>

    <script>
        let ws = null;
        let isRunning = false;
        let availableSkills = [];
        let activeSkillId = "";

        function toggleSkillPicker() {
            const panel = document.getElementById('skillPickerPanel');
            panel.classList.toggle('open');
        }

        function renderSkillDropdown() {
            const dropdown = document.getElementById('skillDropdown');
            const labelEl = document.getElementById('selectedSkillLabel');

            dropdown.innerHTML = '';

            if (!availableSkills.length) {
                dropdown.innerHTML = '<option value="">No skills available</option>';
                labelEl.textContent = 'Selected Skill: None';
                return;
            }

            for (const skill of availableSkills) {
                const opt = document.createElement('option');
                opt.value = skill.id;
                opt.textContent = skill.label;
                if (skill.id === activeSkillId) {
                    opt.selected = true;
                }
                dropdown.appendChild(opt);
            }

            const current = availableSkills.find(s => s.id === activeSkillId) || availableSkills[0];
            if (current) {
                activeSkillId = current.id;
                labelEl.textContent = `Selected Skill: ${current.label}`;
            }
        }

        async function loadSkills() {
            try {
                const res = await fetch('/skills');
                const data = await res.json();
                availableSkills = data.skills || [];
                activeSkillId = data.active_skill_id || (availableSkills[0] ? availableSkills[0].id : '');
                renderSkillDropdown();
            } catch (_) {
                document.getElementById('skillDropdown').innerHTML = '<option value="">Unable to load skills</option>';
            }
        }

        async function chooseSkill(skillId) {
            if (!skillId) return;
            const res = await fetch('/select-skill', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ skill_id: skillId })
            });
            if (res.ok) {
                const data = await res.json();
                activeSkillId = data.active_skill_id || skillId;
                renderSkillDropdown();
                document.getElementById('status').textContent = 'Status: Skill ready.';
            }
        }

        function toggleSession() {
            const btn = document.getElementById('toggleBtn');
            const statusDiv = document.getElementById('status');

            if (!isRunning) {
                const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
                ws = new WebSocket(`${protocol}//${window.location.host}/ws-assessment`);

                ws.onopen = () => {
                    isRunning = true;
                    btn.textContent = "Stop Program";
                    btn.className = "btn stop";
                    statusDiv.textContent = "Status: Listening via Laptop Microphone...";
                };

                ws.onmessage = (event) => {
                    const data = JSON.parse(event.data);
                    if (data.type === "error") {
                        statusDiv.textContent = `Status: ${data.message}`;
                        stopSession();
                    } else if (data.type === "complete") {
                        statusDiv.textContent = "Status: Assessment Complete! Opening report & closing server...";
                        stopSession();
                        if (data.report_url) {
                            window.open(data.report_url, '_blank', 'noopener,noreferrer');
                        }
                    }
                };

                ws.onerror = () => {
                    statusDiv.textContent = "Status: Connection Error";
                    stopSession();
                };

                ws.onclose = () => {
                    stopSession();
                };
            } else {
                if (ws && ws.readyState === WebSocket.OPEN) {
                    ws.close();
                }
                stopSession();
            }
        }

        function stopSession() {
            isRunning = false;
            const btn = document.getElementById('toggleBtn');
            const statusDiv = document.getElementById('status');
            btn.textContent = "Start Assessment";
            btn.className = "btn";
            if (statusDiv.textContent.includes("Listening")) {
                statusDiv.textContent = "Status: Stopped";
            }
        }

        loadSkills();
    </script>
</body>
</html>
"""


# /* *************************************************
#        HTTP GET / (HOME PAGE)
#
#        @return str: Rendered HTML_TEMPLATE web page
#        @note: HTTP GET is used when the browser simply fetches or
#        reads data without changing server state. When you navigate to
#        http://127.0.0.1:8000/ in your browser, it sends a GET request
#        here to load the assessment portal interface.
# - ************************************************* */
@app.get("/", response_class=HTMLResponse)
async def get_index() -> str:
    return HTML_TEMPLATE


# /* *************************************************
#        HTTP GET /skills (LIST AVAILABLE RUBRICS)
#
#        @return dict: {"active_skill_id": str, "skills": list[dict]}
#        @raises HTTPException (404): If configs/ directory is missing
#        @note: Triggered automatically via GET when the web page loads
#        (inside JS loadSkills()). Reads available .json rubrics from
#        configs/ so the dropdown menu can display clean skill titles.
# - ************************************************* */
@app.get("/skills")
async def get_skills() -> dict:
    global selected_config_path
    try:
        skills = discover_skill_rubrics()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if not selected_config_path and skills:
        resolved_default = _resolve_allowed_skill_path(skills[0]["id"])
        if resolved_default:
            selected_config_path = resolved_default
    return {
        "active_skill_id": selected_config_path.name if selected_config_path else "",
        "skills": skills,
    }


# /* *************************************************
#        HTTP POST /select-skill (SET ACTIVE SKILL)
#
#        @param req (SkillSelectionRequest): JSON body with {"skill_id": "..."}
#        @return dict: Confirmation status, active_skill_id, and display label
#        @raises HTTPException (404): If configs/ or the chosen skill is invalid
#        @note: HTTP POST is used when the browser sends data to update
#        state on the server. When the user selects a skill from the dropdown,
#        JS chooseSkill() sends a POST request here so the server updates
#        selected_config_path before the microphone assessment starts.
# - ************************************************* */
@app.post("/select-skill")
async def select_skill(req: SkillSelectionRequest) -> dict:
    global selected_config_path
    if not _get_configs_directories():
        raise HTTPException(
            status_code=404,
            detail=f"Required '{CONFIGS_DIR_NAME}/' directory not found in current working directory.",
        )
    resolved = _resolve_allowed_skill_path(req.skill_id)
    if not resolved:
        raise HTTPException(status_code=404, detail="Selected skill is not available.")
    selected_config_path = resolved
    return {
        "status": "ok",
        "active_skill_id": selected_config_path.name,
        "label": format_skill_display_name(selected_config_path),
    }


# /* *************************************************
#        HTTP GET /report-view (AUTHENTICATED REPORT VIEW)
#
#        @param token (str): Required secret session token passed via query
#                            string (?token=...)
#        @return FileResponse | HTMLResponse: Generated HTML evaluation report
#                if the token matches; 403 Forbidden if missing/invalid;
#                404 Not Found if no report exists yet
#        @note: Security fix for unauthenticated access on shared workstations.
#        Requires a per-assessment cryptographic token generated via
#        secrets.token_urlsafe(16) and validates it with secrets.compare_digest()
#        (which prevents timing attacks) so unauthorized tabs or local users
#        cannot read latest_report_path without the exact session URL.
# - ************************************************* */
@app.get("/report-view")
async def view_report(token: str = Query(default="")):
    global latest_report_path, latest_report_token
    if not latest_report_token or not token or not secrets.compare_digest(token, latest_report_token):
        return HTMLResponse("<h3>Unauthorized: Invalid or missing report access token.</h3>", status_code=403)
    if latest_report_path and latest_report_path.is_file():
        return FileResponse(latest_report_path, media_type="text/html")
    return HTMLResponse("<h3>Report not found or session not completed yet.</h3>", status_code=404)


# /* *************************************************
#        WEBSOCKET /ws-assessment (LIVE AUDIO SESSION)
#
#        @param websocket (WebSocket): Two-way persistent client connection
#        @return None
#        @note: Opens when the user clicks "Start Assessment". Includes:
#        1) Origin Validation (Anti-CSRF / Anti-CSWSH): Checks the browser's
#           "Origin" header against ALLOWED_ORIGINS ("http://127.0.0.1:8000"
#           and "http://localhost:8000") BEFORE calling websocket.accept().
#           If another website tries to open a WebSocket to localhost:8000,
#           the connection is immediately rejected with code 1008.
#        2) Single-Session Concurrency Lock (_assessment_lock): Prevents two
#           browser tabs from starting overlapping sessions that fight over
#           the laptop microphone.
#        3) Sanitized Error Reporting: Catches FileNotFoundError and ValueError
#           from load_configured_rubric() and sends safe user-facing messages
#           without exposing raw internal file paths or JSONDecodeError traces.
#        4) Direct Browser Opening (auto_open=True), Troubleshooting ZIP Log
#           Export (including raw_transcript.txt in ../Troubleshooting), &
#           Tokenized URL: Opens the local file:// report directly in the
#           user's browser, writes the troubleshooting ZIP archive outside the
#           current working directory, and attaches a fresh token.
# - ************************************************* */
@app.websocket("/ws-assessment")
async def websocket_assessment(websocket: WebSocket) -> None:
    global latest_report_path, latest_report_token

    # Security Check 1: Validate Origin header before accepting WebSocket (prevents CSWSH/CSRF)
    origin = (websocket.headers.get("origin") or "").rstrip("/")
    if origin not in ALLOWED_ORIGINS:
        await websocket.close(code=1008)
        return

    # Security Check 2: Reject concurrent sessions if microphone assessment is already active
    if _assessment_lock.locked():
        await websocket.accept()
        await safe_ws_send(websocket, {
            "type": "error",
            "time": datetime.now().strftime("%H:%M:%S"),
            "message": "An assessment session is already in progress.",
        })
        await websocket.close(code=1008)
        return

    async with _assessment_lock:
        await websocket.accept()

        try:
            active_config = load_configured_rubric()
        except FileNotFoundError:
            await safe_ws_send(websocket, {
                "type": "error",
                "time": datetime.now().strftime("%H:%M:%S"),
                "message": "Configuration Error: Required skill rubric files were not found.",
            })
            await websocket.close(code=1008)
            return
        except ValueError as exc:
            await safe_ws_send(websocket, {
                "type": "error",
                "time": datetime.now().strftime("%H:%M:%S"),
                "message": f"Configuration Error: {exc}",
            })
            await websocket.close(code=1008)
            return
        except Exception:
            await safe_ws_send(websocket, {
                "type": "error",
                "time": datetime.now().strftime("%H:%M:%S"),
                "message": "Configuration Error: Unable to load the selected skill rubric.",
            })
            await websocket.close(code=1008)
            return

        # Instantiates SkillsAssessmentEngine and VADAudioTranscriber with matching VAD settings
        engine = SkillsAssessmentEngine(config_data=active_config)

        transcriber = VADAudioTranscriber(
            sample_rate=16000,
            silence_duration_ms=800,
            initial_prompt=NURSING_INITIAL_PROMPT,
            model_size="base",
            max_buffer_seconds=12.0,
        )

        transcript_buffer: list[UtteranceEntry] = []
        transcriber.start_stream()
        should_shutdown_server = False

        try:
            while True:
                spoken_text = await asyncio.to_thread(transcriber.get_speech_utterance, 0.5)
                current_time = datetime.now().strftime("%H:%M:%S")

                if spoken_text:
                    cleaned = spoken_text.strip()
                    if cleaned:
                        # stop program flags detected via regex
                        if re.search(r"\bstop\s+program\b", cleaned, re.IGNORECASE):
                            sub_text = re.sub(r"\bstop\s+program\b", "", cleaned, flags=re.IGNORECASE).strip()
                            if sub_text:
                                transcript_buffer.append(UtteranceEntry(timestamp=current_time, text=sub_text))
                            should_shutdown_server = True
                            break

                        transcript_buffer.append(UtteranceEntry(timestamp=current_time, text=cleaned))

                await asyncio.sleep(0.1)

        except WebSocketDisconnect:
            should_shutdown_server = True
        finally:
            final_text = transcriber.flush_final_speech()
            if final_text:
                final_clean = re.sub(r"\bstop\s+program\b", "", final_text, flags=re.IGNORECASE).strip()
                if final_clean:
                    current_time = datetime.now().strftime("%H:%M:%S")
                    transcript_buffer.append(UtteranceEntry(timestamp=current_time, text=final_clean))

            transcriber.stop_stream()

            evaluator = ProcedureStepEvaluator(engine.procedure_steps)
            evaluator.process_pass_two(transcript_buffer)

            # Open the local file:// HTML report directly in the browser before server shutdown
            latest_report_path = ReportGenerator.generate_annotated_html_report(
                metadata=engine.metadata,
                audit_results=evaluator.audit_results,
                auto_open=True,
            )
            latest_report_token = secrets.token_urlsafe(16)

            # Save raw_transcript.txt, evaluation_audit.json, and HTML report into ../Troubleshooting
            try:
                ReportGenerator.create_zip_log(
                    html_report_path=latest_report_path,
                    transcript_buffer=transcript_buffer,
                    audit_results=evaluator.audit_results,
                )
            except Exception as zip_err:
                print(f"⚠️ Could not save Troubleshooting ZIP archive: {zip_err}")

            await safe_ws_send(websocket, {
                "type": "complete",
                "report_url": f"/report-view?token={latest_report_token}" if not should_shutdown_server else "",
            })

            if should_shutdown_server:
                schedule_server_shutdown(delay_seconds=0.8)


# /* *************************************************
#        MAIN ENTRY POINT
#
#        @note: Launches Uvicorn bound strictly to localhost (127.0.0.1)
#        on port 8000 with reload=False so a single server process runs
#        and can cleanly shut down when the assessment finishes.
# - ************************************************* */
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000, reload=False)


