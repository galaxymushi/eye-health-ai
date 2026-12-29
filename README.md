# Eye Health AI from Scratch

A minimal text model trained entirely from scratch with **NumPy** only. No deep learning frameworks. The model answers simple eye‑health questions.

## What it does

- Trains on a small eye‑health Q&A corpus (provided in `data/eye_health.txt`).
- Learns to map question → answer by predicting the next character many times.
- After training, a **FastAPI** service serves answers via HTTP (no API key).

## Project structure
```
.
├── data/
│   └── eye_health.txt      # Q&A corpus (replace/extend your own data)
├── model.py                # CharModel: tiny neural n-gram from scratch
├── train.py                # Train the model → saves model.npz
├── app.py                  # FastAPI web service (runs on CPU)
├── requirements.txt        # Python dependencies
└── README.md
```

## Quick start

### 1. Train the model
```bash
python train.py
```
This reads `data/eye_health.txt`, builds a vocabulary, trains for 200 epochs, and writes `model.npz`.

### 2. Run the web service
```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```
Visit `http://127.0.0.1:8000` and type an eye‑health question.

### 3. Quick demo after training
```
Q: What causes dry eyes? A: Dry eyes happen when tears do not provide enough lubrication...
```

## Deploying to the cloud (CPU only)

The app can be deployed on any platform that runs Python on CPU. Below are three free options:

### A. Hugging Face Spaces (recommended, includes Gradio UI)
1. Create a free HF account at https://huggingface.co/join.
2. In a new repo, upload these files: `app.py`, `train.py`, `data/eye_health.txt`, `model.py`, `requirements.txt`.
3. Add a `README.md` and a `spaces.py` (or use the default Gradio demo). The simplest way:
   - Add a `gradio_demo.py` that imports `app` and runs it, OR
   - Use the HF Space UI to paste the FastAPI URL.
4. HF Spaces gives you a public URL; the container runs on CPU.

### B. Render.com (free tier)
1. Sign up at https://render.com.
2. New Web Service → GitHub repo (upload files above).
3. Build command: `pip install -r requirements.txt`
4. Start command: `uvicorn app:app --host 0.0.0.0 --port $PORT`
5. Render gives you a public URL; runs on their free CPU container.

### C. Railway or Fly.io (free tier similar steps)
- Same idea: push to GitHub, connect the service, set start command to `uvicorn app:app --host 0.0.0.0 --port $PORT`.

## Customizing the model

- **Replace data**: Edit `data/eye_health.txt` with your own Q&A pairs (keep the `Q:` / `A:` format). You can add Swahili questions if you wish; the model will learn from whatever characters appear.
- **Change model size**: Edit `train.py` → `context`, `hidden`, `epochs`, `lr`.
- **Retrain**: Run `python train.py` again after changing data.

## Limitations
- The model is tiny (one hidden layer, character‑level). It can produce plausible‑sounding answers but may also generate nonsense or unsafe advice.
- Not a substitute for professional medical advice.
- For serious use, use larger datasets, more sophisticated models, and validation by experts.

## License
MIT (feel free to use, modify, share).
"""