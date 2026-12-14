from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, FileResponse
import asyncio
import json
import os
from datetime import datetime
from pathlib import Path
import re

from skills_engine import (
    ProcedureStepEvaluator,
    ReportGenerator,
    SkillsAssessmentEngine,
    UtteranceEntry,
    VADAudioTranscriber,
    resolve_config_path,
    validate_no_empty_keywords,
)

app = FastAPI(title="Clinical Skills Assessment Server")

DEFAULT_CONFIG_ENV_VAR = "SKILLS_RUBRIC_CONFIG"
DEFAULT_CONFIG_RELATIVE_PATH = "configs/Safety_Measures_All_Skills_doc_1.json"

# Store the path to the latest generated report globally for web viewing
latest_report_path: Path | None = None


def load_configured_rubric() -> dict:
    """Loads and validates the rubric JSON configuration without using sample data."""
    configured_target = os.environ.get(DEFAULT_CONFIG_ENV_VAR, "").strip() or DEFAULT_CONFIG_RELATIVE_PATH
    config_path = resolve_config_path(configured_target)
    if not config_path or not config_path.is_file():
        raise FileNotFoundError(
            f"Rubric configuration file not found for '{configured_target}'. "
            f"Set {DEFAULT_CONFIG_ENV_VAR} to a valid rubric JSON file."
        )

    with config_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    if not isinstance(data, dict):
        raise ValueError("Rubric configuration root must be a JSON object.")

    engine_preview = SkillsAssessmentEngine(config_data=data)
    if not engine_preview.procedure_steps:
        raise ValueError("Rubric configuration contains no procedure steps.")

    validate_no_empty_keywords(engine_preview.procedure_steps)
    return data


async def safe_ws_send(websocket: WebSocket, payload: dict) -> bool:
    """Sends JSON over WebSocket if still connected."""
    try:
        await websocket.send_text(json.dumps(payload))
        return True
    except (WebSocketDisconnect, RuntimeError):
        return False


# HTML Frontend served directly by FastAPI (does not render raw speech-to-text)
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>786 Clinical Skills Assessment Portal</title>
    <style>
        body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #f8fafc; color: #1e293b; margin: 0; padding: 40px; display: flex; justify-content: center; }
        .card { background: white; padding: 40px; border-radius: 16px; box-shadow: 0 10px 25px -5px rgba(0,0,0,0.1); width: 100%; max-width: 600px; text-align: center; }
        h1 { color: #0f172a; font-size: 1.5rem; margin-bottom: 8px; }
        p { color: #64748b; font-size: 0.95rem; margin-bottom: 24px; }
        .btn { background: #2563eb; color: white; border: none; padding: 14px 28px; font-size: 1rem; font-weight: 600; border-radius: 8px; cursor: pointer; transition: background 0.2s; }
        .btn:hover { background: #1d4ed8; }
        .btn.stop { background: #dc2626; }
        .btn.stop:hover { background: #b91c1c; }
        #status { margin-top: 20px; font-weight: 500; font-family: monospace; color: #475569; }
        #activity-box { margin-top: 20px; background: #f1f5f9; padding: 15px; border-radius: 8px; text-align: left; max-height: 150px; overflow-y: auto; font-size: 0.85rem; font-family: monospace; }
    </style>
</head>
<body>
    <div class="card">
        <h1>All Skills Evaluation</h1>
        <p>Click start, perform your procedure out loud into your laptop microphone, state <strong>"Next"</strong> between steps, and say <strong>"Stop Program"</strong> when finished.</p>

        <button id="toggleBtn" class="btn" onclick="toggleSession()">Start Assessment</button>
        <div id="status">Status: Idle</div>
        <div id="activity-box">Session activity updates will appear here...</div>
    </div>

    <script>
        let ws = null;
        let isRunning = false;

        function appendActivity(timeStr, message) {
            const activityBox = document.getElementById('activity-box');
            const entry = document.createElement('div');
            entry.textContent = `[${timeStr}] ${message}`;
            activityBox.appendChild(entry);
            activityBox.scrollTop = activityBox.scrollHeight;
        }

        function toggleSession() {
            const btn = document.getElementById('toggleBtn');
            const statusDiv = document.getElementById('status');
            const activityBox = document.getElementById('activity-box');

            if (!isRunning) {
                const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
                ws = new WebSocket(`${protocol}//${window.location.host}/ws-assessment`);

                ws.onopen = () => {
                    isRunning = true;
                    btn.textContent = "Stop Program";
                    btn.className = "btn stop";
                    statusDiv.textContent = "Status: Listening via Laptop Microphone...";
                    activityBox.innerHTML = "";
                };

                ws.onmessage = (event) => {
                    const data = JSON.parse(event.data);
                    if (data.type === "event") {
                        appendActivity(data.time, data.message);
                    } else if (data.type === "error") {
                        statusDiv.textContent = `Status: ${data.message}`;
                        stopSession();
                    } else if (data.type === "complete") {
                        statusDiv.textContent = "Status: Assessment Complete! Opening report...";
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
    </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def get_index() -> str:
    return HTML_TEMPLATE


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

    try:
        await safe_ws_send(websocket, {
            "type": "event",
            "time": datetime.now().strftime("%H:%M:%S"),
            "message": f"Microphone active on [{transcriber.device_name}]. Speak your procedure...",
        })

        while True:
            spoken_text = await asyncio.to_thread(transcriber.get_speech_utterance, 0.3)
            current_time = datetime.now().strftime("%H:%M:%S")

            if spoken_text:
                cleaned = spoken_text.strip()
                if cleaned:
                    if re.search(r"\bstop\s+program\b", cleaned, re.IGNORECASE):
                        sub_text = re.sub(r"\bstop\s+program\b", "", cleaned, flags=re.IGNORECASE).strip()
                        if sub_text:
                            transcript_buffer.append(UtteranceEntry(timestamp=current_time, text=sub_text))
                        await safe_ws_send(websocket, {
                            "type": "event",
                            "time": current_time,
                            "message": "Stop command received. Finalizing evaluation...",
                        })
                        break

                    transcript_buffer.append(UtteranceEntry(timestamp=current_time, text=cleaned))
                    await safe_ws_send(websocket, {
                        "type": "event",
                        "time": current_time,
                        "message": "Speech segment captured for evaluation.",
                    })

            await asyncio.sleep(0.1)

    except WebSocketDisconnect:
        pass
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


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)