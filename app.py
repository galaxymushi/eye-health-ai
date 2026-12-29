"""Web app that serves the from-scratch eye-health model. No API key required."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel
from model import CharModel

MODEL_PATH = os.environ.get("MODEL_PATH", "model.npz")
model = CharModel.load(MODEL_PATH)

app = FastAPI(title="Eye Health AI (from scratch)")

class AskRequest(BaseModel):
    question: str

@app.get("/", response_class=HTMLResponse)
def index():
    return """<!doctype html>
<html><head><title>Eye Health AI</title></head>
<body style="font-family:sans-serif;max-width:700px;margin:40px auto">
<h1>Eye Health AI (trained from scratch)</h1>
<p>Ask a question about eye health.</p>
<input id="q" style="width:100%;padding:8px" placeholder="e.g. What causes dry eyes?">
<button onclick="ask()" style="margin-top:8px;padding:8px 16px">Ask</button>
<pre id="a" style="white-space:pre-wrap;background:#f4f4f4;padding:12px;margin-top:12px"></pre>
<script>
async function ask(){
  const q=document.getElementById('q').value;
  const r=await fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:q})});
  const d=await r.json();
  document.getElementById('a').textContent=d.answer;
}
</script></body></html>"""

@app.post("/ask")
def ask(req: AskRequest):
    prompt = "Q: " + req.question.strip() + " A:"
    answer = model.generate(prompt, max_new=160, temperature=0.0)
    # stop at next Q: if present
    if "Q:" in answer:
        answer = answer.split("Q:")[0]
    return JSONResponse({"answer": answer.strip()})

@app.get("/health")
def health():
    return {"status": "ok"}