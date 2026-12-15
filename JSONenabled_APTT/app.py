from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel
import asyncio
import json
import os
import threading
from datetime import datetime
from pathlib import Path
import re

from skills_engine import (
    ProcedureStepEvaluator,
    ReportGenerator,
    SkillsAssessmentEngine,
    UtteranceEntry,
    VADAudioTranscriber,
    format_skill_display_name,
    validate_no_empty_keywords,
)

app = FastAPI(title="Clinical Skills Assessment Server")

DEFAULT_CONFIG_ENV_VAR = "SKILLS_RUBRIC_CONFIG"
CONFIGS_DIR_NAME = "configs"

# Store active skill selection and latest report path on the server
latest_report_path: Path | None = None
selected_config_path: Path | None = None
_shutdown_started = False
_shutdown_lock = threading.Lock()


class SkillSelectionRequest(BaseModel):
    skill_id: str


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


def _get_configs_directories() -> list[Path]:
    """Returns the configs/ directory in the current working directory if it exists."""
    candidate_dir = (Path.cwd().resolve() / CONFIGS_DIR_NAME).resolve()
    return [candidate_dir] if candidate_dir.is_dir() else []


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


def load_configured_rubric() -> dict:
    """Loads and validates only the chosen .json rubric file from configs/."""
    global selected_config_path

    if not _get_configs_directories():
        raise FileNotFoundError(
            f"Required '{CONFIGS_DIR_NAME}/' directory not found in current working directory."
        )

    if selected_config_path and selected_config_path.is_file() and selected_config_path.suffix.lower() == ".json":
        with selected_config_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if _is_valid_rubric_payload(data):
            return data

    env_target = os.environ.get(DEFAULT_CONFIG_ENV_VAR, "").strip()
    if env_target:
        resolved_env = _resolve_allowed_skill_path(env_target)
        if resolved_env:
            with resolved_env.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
            if _is_valid_rubric_payload(data):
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

    selected_config_path = default_path
    with default_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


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

# serilializes payload to JSON and sends it over WebSocket, catching WebSocketDisconnect and RuntimeError where dropped connects do not raise unhandled exceptions
async def safe_ws_send(websocket: WebSocket, payload: dict) -> bool:
    """Sends JSON over WebSocket if still connected."""
    try:
        await websocket.send_text(json.dumps(payload))
        return True
    except (WebSocketDisconnect, RuntimeError):
        return False


# HTML Frontend served directly by FastAPI (hides file formats/paths and raw speech-to-text)
# renders single page UI to choose a skill and start/stop assessment. Skills HTML DOM function loadSkills(skillId), toggleSession() opens WebSocket
# instantiates SkillsAssessmentEngine and VADAudioTranscriber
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
                        statusDiv.textContent = "Status: Assessment Complete! Server shutting down...";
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


@app.get("/", response_class=HTMLResponse)
async def get_index() -> str:
    return HTML_TEMPLATE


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


@app.get("/report-view")
async def view_report():
    global latest_report_path
    if latest_report_path and latest_report_path.is_file():
        return FileResponse(latest_report_path, media_type="text/html")
    return HTMLResponse("<h3>Report not found or session not completed yet.</h3>", status_code=404)


@app.websocket("/ws-assessment")
async def websocket_assessment(websocket: WebSocket) -> None:
    await websocket.accept()
    global latest_report_path

    try:
        active_config = load_configured_rubric()
    except FileNotFoundError as exc:
        await safe_ws_send(websocket, {
            "type": "error",
            "time": datetime.now().strftime("%H:%M:%S"),
            "message": f"FileNotFoundError: {exc}",
        })
        await websocket.close(code=1008)
        return
    except Exception as exc:
        await safe_ws_send(websocket, {
            "type": "error",
            "time": datetime.now().strftime("%H:%M:%S"),
            "message": f"Configuration Error: {exc}",
        })
        await websocket.close(code=1008)
        return

    engine = SkillsAssessmentEngine(config_data=active_config)

    transcriber = VADAudioTranscriber(
        sample_rate=16000,
        silence_duration_ms=500,
        initial_prompt=(
            "Verifying healthcare provider orders and hospital policy. "
            "Gathering equipment, checking expiration dates. "
            "Performing hand hygiene, putting on PPE. Next."
        ),
        model_size="tiny",
        max_buffer_seconds=6.0,
    )

    transcript_buffer: list[UtteranceEntry] = []
    transcriber.start_stream()
    should_shutdown_server = False

    try:
        while True:
            # stop program flags detected via regex
            spoken_text = await asyncio.to_thread(transcriber.get_speech_utterance, 0.3)
            current_time = datetime.now().strftime("%H:%M:%S")

            if spoken_text:
                cleaned = spoken_text.strip()
                if cleaned:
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

        latest_report_path = ReportGenerator.generate_annotated_html_report(
            metadata=engine.metadata,
            audit_results=evaluator.audit_results,
            auto_open=False,
        )

        await safe_ws_send(websocket, {
            "type": "complete",
            "report_url": "/report-view",
        })

        if should_shutdown_server:
            schedule_server_shutdown(delay_seconds=0.8)

# launches Uvicorn
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000, reload=False)