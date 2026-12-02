from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
import json
import asyncio
from pathlib import Path

# Import your core classes and functions from your existing script
from skills_engine import (
    SkillsAssessmentEngine, 
    resolve_config_path, 
    validate_no_empty_keywords,
    SAMPLE_RUBRIC_CONFIG
)

app = FastAPI(title="Clinical Skills Assessment Server")

# HTML Frontend served directly by FastAPI for easy laptop demoing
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
        <p>Click start, perform your procedure out loud, state <strong>"Next"</strong> between steps, and say <strong>"Stop Program"</strong> when finished.</p>
        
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
                // Connect to FastAPI backend via WebSocket
                ws = new WebSocket(`ws://${window.location.host}/ws-assessment`);
                
                ws.onopen = () => {
                    isRunning = true;
                    btn.textContent = "Stop Program";
                    btn.className = "btn stop";
                    statusDiv.textContent = "Status: 🎙️ Listening & Recording Audio...";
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
                        // Open the generated report automatically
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

@app.websocket("/ws-assessment")
async def websocket_assessment(websocket: WebSocket):
    await websocket.accept()
    
    # Load configuration (using your sample rubric or custom config)
    active_config = SAMPLE_RUBRIC_CONFIG
    engine = SkillsAssessmentEngine(config_data=active_config)
    
    # Mocking a live stream loop feed back to client for demo presentation
    try:
        await asyncio.sleep(1)
        # Simulate real-time interaction feedback loop for your management demo
        await websocket.send_text(json.dumps({
            "type": "transcript", 
            "time": "12:00:01", 
            "text": "Verifying healthcare provider orders and hospital policy."
        }))
        await asyncio.sleep(2)
        await websocket.send_text(json.dumps({
            "type": "transcript", 
            "time": "12:00:04", 
            "text": "Next"
        }))
        await asyncio.sleep(2)
        
        # Run report generation process
        report_path = engine.run_mock_web_report() # or trigger your ReportGenerator here
        
        await websocket.send_text(json.dumps({
            "type": "complete",
            "report_url": f"/report-view"
        }))
        
    except WebSocketDisconnect:
        print("Client disconnected from assessment session.")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)