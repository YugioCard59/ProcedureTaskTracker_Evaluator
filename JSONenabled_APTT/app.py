from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, FileResponse
import json
import asyncio
import re
from datetime import datetime
from pathlib import Path

# Import core classes and functions from your skills engine
from skills_engine import (
    SkillsAssessmentEngine, 
    VADAudioTranscriber,
    ProcedureStepEvaluator,
    ReportGenerator,
    UtteranceEntry,
    SAMPLE_RUBRIC_CONFIG
)

app = FastAPI(title="Clinical Skills Assessment Server")

# Store the path to the latest generated report globally for web viewing
latest_report_path: Path | None = None

# HTML Frontend served directly by FastAPI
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
        #transcript-box { margin-top: 20px; background: #f1f5f9; padding: 15px; border-radius: 8px; text-align: left; max-height: 150px; overflow-y: auto; font-size: 0.85rem; font-family: monospace; }
    </style>
</head>
<body>
    <div class="card">
        <h1>Bedside Nursing Hand Hygiene & Safety Evaluation</h1>
        <p>Click start, perform your procedure out loud into your laptop microphone, state <strong>"Next"</strong> between steps, and say <strong>"Stop Program"</strong> when finished.</p>
        
        <button id="toggleBtn" class="btn" onclick="toggleSession()">Start Assessment</button>
        <div id="status">Status: Idle</div>
        <div id="transcript-box">Live transcript feed will appear here...</div>
    </div>

    <script>
        let ws = null;
        let isRunning = false;

        function toggleSession() {
            const btn = document.getElementById('toggleBtn');
            const statusDiv = document.getElementById('status');
            const transcriptBox = document.getElementById('transcript-box');

            if (!isRunning) {
                ws = new WebSocket(`ws://${window.location.host}/ws-assessment`);
                
                ws.onopen = () => {
                    isRunning = true;
                    btn.textContent = "Stop Program";
                    btn.className = "btn stop";
                    statusDiv.textContent = "Status: 🎙️ Listening via Laptop Microphone...";
                    transcriptBox.innerHTML = "";
                };

                ws.onmessage = (event) => {
                    const data = JSON.parse(event.data);
                    if (data.type === "transcript") {
                        transcriptBox.innerHTML += `[${data.time}] HEARD: ${data.text}<br>`;
                        transcriptBox.scrollTop = transcriptBox.scrollHeight;
                    } else if (data.type === "complete") {
                        statusDiv.textContent = "Status: ✅ Assessment Complete! Opening report...";
                        stopSession();
                        if(data.report_url) {
                            window.open(data.report_url, '_blank');
                        }
                    }
                };

                ws.onerror = (err) => {
                    statusDiv.textContent = "Status: ❌ Connection Error";
                    stopSession();
                };

                ws.onclose = () => {
                    stopSession();
                };

            } else {
                if (ws) ws.close();
                stopSession();
            }
        }

        function stopSession() {
            isRunning = false;
            const btn = document.getElementById('toggleBtn');
            const statusDiv = document.getElementById('status');
            btn.textContent = "Start Assessment";
            btn.className = "btn";
            if(statusDiv.textContent.includes("Listening")) {
                statusDiv.textContent = "Status: Stopped";
            }
        }
    </script>
</body>
</html>
"""

@app.get("/", response_class=HTMLResponse)
async def get_index():
    return HTML_TEMPLATE

@app.get("/report-view")
async def view_report():
    global latest_report_path
    if latest_report_path and latest_report_path.exists():
        return FileResponse(latest_report_path)
    return HTMLResponse("<h3>Report not found or session not completed yet.</h3>", status_code=404)

@app.websocket("/ws-assessment")
async def websocket_assessment(websocket: WebSocket):
    await websocket.accept()
    global latest_report_path
    
    active_config = SAMPLE_RUBRIC_CONFIG
    engine = SkillsAssessmentEngine(config_data=active_config)
    
    # Initialize real VAD Audio Transcriber with model_size="tiny" to eliminate lag
    transcriber = VADAudioTranscriber(
        sample_rate=16000,
        silence_duration_ms=500,
        initial_prompt="Verifying healthcare provider orders and hospital policy. Gathering equipment, checking expiration dates. Performing hand hygiene, putting on PPE. Next.",
        model_size="tiny",
        max_buffer_seconds=6.0
    )
    
    transcript_buffer: list[UtteranceEntry] = []
    transcriber.start_stream()
    
    try:
        await websocket.send_text(json.dumps({
            "type": "transcript",
            "time": datetime.now().strftime("%H:%M:%S"),
            "text": f"Microphone active on [{transcriber.device_name}]. Speak your procedure..."
        }))

        while True:
            # Non-blocking poll of speech utterances from the microphone stream
            spoken_text = await asyncio.to_thread(transcriber.get_speech_utterance, 0.3)
            current_time = datetime.now().strftime("%H:%M:%S")

            if spoken_text:
                cleaned = spoken_text.strip()
                if cleaned:
                    print(f"[{current_time}] HEARD: {cleaned}")
                    
                    # Check if user said "stop program"
                    if re.search(r"\bstop\s+program\b", cleaned, re.IGNORECASE):
                        sub_text = re.sub(r"\bstop\s+program\b", "", cleaned, flags=re.IGNORECASE).strip()
                        if sub_text:
                            transcript_buffer.append(UtteranceEntry(timestamp=current_time, text=sub_text))
                            await websocket.send_text(json.dumps({
                                "type": "transcript",
                                "time": current_time,
                                "text": sub_text
                            }))
                        break

                    transcript_buffer.append(UtteranceEntry(timestamp=current_time, text=cleaned))
                    await websocket.send_text(json.dumps({
                        "type": "transcript",
                        "time": current_time,
                        "text": cleaned
                    }))

            await asyncio.sleep(0.1)

    except WebSocketDisconnect:
        print("Client disconnected from WebSocket session.")
    finally:
        # Flush any remaining speech buffer on exit
        final_text = transcriber.flush_final_speech()
        if final_text:
            final_clean = re.sub(r"\bstop\s+program\b", "", final_text, flags=re.IGNORECASE).strip()
            if final_clean:
                current_time = datetime.now().strftime("%H:%M:%S")
                transcript_buffer.append(UtteranceEntry(timestamp=current_time, text=final_clean))

        transcriber.stop_stream()

        # Run real evaluation pass using ProcedureStepEvaluator
        evaluator = ProcedureStepEvaluator(engine.procedure_steps)
        evaluator.process_pass_two(transcript_buffer)

        # Generate HTML report
        latest_report_path = ReportGenerator.generate_annotated_html_report(
            metadata=engine.metadata,
            audit_results=evaluator.audit_results,
            auto_open=False
        )

        # Notify frontend that assessment is complete and provide report URL
        await websocket.send_text(json.dumps({
            "type": "complete",
            "report_url": "/report-view"
        }))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
