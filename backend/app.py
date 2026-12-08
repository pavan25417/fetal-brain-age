"""FastAPI server: serves the website and runs the model with ONNX Runtime.

The model was trained in PyTorch (model.py) and converted with export_onnx.py.
ONNX Runtime needs far less memory than PyTorch, so this fits a free server.
"""

import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from inference import input_preview, preprocess_image

BACKEND_DIR = Path(__file__).resolve().parent
MODEL_FILE = "fetal_age.onnx"
MODEL_PATH = Path(os.environ.get("MODEL_PATH", BACKEND_DIR / MODEL_FILE))
# The model file is kept on the Hugging Face Hub, not in git.
MODEL_REPO = os.environ.get("MODEL_REPO", "pavan25417/fetal-brain-age")
FRONTEND_DIR = Path(os.environ.get("FRONTEND_DIR", BACKEND_DIR.parent / "dist"))
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB per image
PLANES = ["axial", "coronal", "sagittal"]

app = FastAPI(title="Fetal Brain Age API")

# Only needed when the Vite dev server (port 5173) calls the API on port 8000.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def find_model() -> Path:
    if MODEL_PATH.exists():
        return MODEL_PATH
    from huggingface_hub import hf_hub_download

    print(f"Downloading {MODEL_FILE} from {MODEL_REPO}...")
    return Path(hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILE))


options = ort.SessionOptions()
options.intra_op_num_threads = int(os.environ.get("MODEL_THREADS", "2"))
session = ort.InferenceSession(str(find_model()), options, providers=["CPUExecutionProvider"])
print("Model loaded.")


def to_percentages(weights: np.ndarray) -> dict:
    """Plane weights as whole percentages that add up to exactly 100."""
    pct = [round(float(w) * 100) for w in weights]
    pct[1] += 100 - sum(pct)  # put any rounding difference on coronal
    return dict(zip(PLANES, pct))


@app.post("/api/predict")
@app.post("/predict")  # old path, kept for the local setup
async def predict_age(
    axial: UploadFile = File(...),
    coronal: UploadFile = File(...),
    sagittal: UploadFile = File(...),
):
    try:
        images = [await f.read() for f in (axial, coronal, sagittal)]
        if max(len(b) for b in images) > MAX_UPLOAD_BYTES:
            raise ValueError("Each image must be under 10 MB.")

        inputs = {plane: preprocess_image(data) for plane, data in zip(PLANES, images)}
        age, weights = session.run(None, inputs)

        return {
            "ga_weeks": round(float(age.item()), 2),
            "weights": to_percentages(weights[0]),
            # what the model actually saw, so the page can show the real edge maps
            "inputs": {plane: input_preview(x) for plane, x in inputs.items()},
        }

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        print(f"Prediction failed: {e!r}")
        raise HTTPException(status_code=500, detail="The model could not process these images.")


@app.get("/api/health")
def health_check():
    return {"status": "ok", "model": "loaded"}


# Serve the built website (npm run build -> dist/) from the same server.
# This goes last so the /api routes above take priority.
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
else:
    @app.get("/")
    def root():
        return {"status": "ok", "hint": "Run `npm run build` to serve the website here."}
