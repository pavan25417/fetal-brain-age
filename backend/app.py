import os
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import torch
import cv2
import numpy as np
from model import FetalAgeModel

BACKEND_DIR = Path(__file__).resolve().parent
WEIGHTS_PATH = Path(os.environ.get("WEIGHTS_PATH", BACKEND_DIR / "best_fetal_model.pth"))
# The trained weights (113 MB) are kept on the Hugging Face Hub, not in git.
WEIGHTS_REPO = os.environ.get("WEIGHTS_REPO", "")
FRONTEND_DIR = Path(os.environ.get("FRONTEND_DIR", BACKEND_DIR.parent / "dist"))
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB per image

app = FastAPI(title="Fetal Brain Age API")

# Allow requests from the Vite frontend
# Only needed when the Vite dev server (port 5173) calls the API on port 8000.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Loading model on {device}...")

def find_weights() -> Path:
    if WEIGHTS_PATH.exists():
        return WEIGHTS_PATH
    if WEIGHTS_REPO:
        from huggingface_hub import hf_hub_download
        print(f"Downloading weights from {WEIGHTS_REPO}...")
        return Path(hf_hub_download(repo_id=WEIGHTS_REPO, filename="best_fetal_model.pth"))
    raise FileNotFoundError(f"No weights at {WEIGHTS_PATH} and WEIGHTS_REPO is not set.")


# Load the trained model. The ImageNet starting weights are only needed for
# training, so they are not downloaded here.
model = FetalAgeModel(pretrained_backbone=False)
model.load_state_dict(torch.load(find_weights(), map_location=device, weights_only=True))
print("Loaded trained weights.")

model.to(device)
model.eval()

def validate_mri(img_color: np.ndarray, img_gray: np.ndarray) -> bool:
    """Heuristic to check if an image is a valid brain MRI scan."""
    # 1. Color check: MRIs are grayscale. If the image has strong color, reject.
    if len(img_color.shape) == 3 and img_color.shape[2] == 3:
        b, g, r = cv2.split(img_color.astype(np.float32))
        diff_bg = np.mean(np.abs(b - g))
        diff_gr = np.mean(np.abs(g - r))
        if diff_bg > 10 or diff_gr > 10: 
            return False # Image has significant color variance

    # 2. Background check: MRIs usually have a lot of dark background.
    dark_pixels = np.count_nonzero(img_gray < 15)
    dark_ratio = dark_pixels / img_gray.size
    if dark_ratio < 0.15: # At least 15% dark background
        return False
    
    # 3. Check structural complexity (Edge density)
    edges = cv2.Canny(img_gray, 30, 100)
    edge_density = np.count_nonzero(edges) / img_gray.size
    if edge_density < 0.002 or edge_density > 0.3: 
        return False

    return True

def auto_crop_brain(img: np.ndarray) -> np.ndarray:
    """Fallback automated cropping to isolate the brain ROI."""
    # Convert to uint8 for CV2 operations
    u8 = (img * 255).astype(np.uint8)
    # Thresholding to find the brain region
    _, thresh = cv2.threshold(u8, 30, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        # Find the largest contour which is likely the brain
        c = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        # Ensure we don't crop too tightly
        padding = 10
        y1 = max(0, y - padding)
        y2 = min(img.shape[0], y + h + padding)
        x1 = max(0, x - padding)
        x2 = min(img.shape[1], x + w + padding)
        return img[y1:y2, x1:x2]
    
    return img

def preprocess_image(image_bytes: bytes) -> torch.Tensor:
    # 1. Decode image bytes
    nparr = np.frombuffer(image_bytes, np.uint8)
    img_color = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img_color is None:
        raise ValueError("Could not decode image")
        
    img_gray = cv2.cvtColor(img_color, cv2.COLOR_BGR2GRAY)

    # 2. Validation Check
    if not validate_mri(img_color, img_gray):
        raise ValueError("Invalid scan detected. Please upload a valid fetal brain MRI (grayscale scan).")

    # 3. Normalize
    img_norm = img_gray.astype(np.float32) / 255.0

    # 4. Auto Crop (ROI Isolation - Novelty 1)
    img_cropped = auto_crop_brain(img_norm)

    # 5. Resize to model input size
    img_final = cv2.resize(img_cropped, (224, 224))

    # 6. Apply Sobel Edge Map (Novelty 2)
    sobel_x = cv2.Sobel(img_final, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(img_final, cv2.CV_32F, 0, 1, ksize=3)
    edge_map = np.sqrt(sobel_x**2 + sobel_y**2)
    edge_map = edge_map / (edge_map.max() + 1e-8)

    # 7. Stack to 2 channels: (original, edge_map)
    stacked = np.stack([img_final, edge_map], axis=0)  # Shape: (2, 224, 224)
    
    # 8. Add batch dimension and convert to Tensor
    tensor = torch.tensor(stacked, dtype=torch.float32).unsqueeze(0)  # Shape: (1, 2, 224, 224)
    return tensor

@app.post("/api/predict")
@app.post("/predict")  # old path, kept for the local setup
async def predict_age(
    axial: UploadFile = File(...),
    coronal: UploadFile = File(...),
    sagittal: UploadFile = File(...)
):
    try:
        # Read files
        ax_bytes = await axial.read()
        cor_bytes = await coronal.read()
        sag_bytes = await sagittal.read()
        if max(len(ax_bytes), len(cor_bytes), len(sag_bytes)) > MAX_UPLOAD_BYTES:
            raise ValueError("Each image must be under 10 MB.")

        # Preprocess each plane
        ax_t = preprocess_image(ax_bytes).to(device)
        cor_t = preprocess_image(cor_bytes).to(device)
        sag_t = preprocess_image(sag_bytes).to(device)

        # Inference
        with torch.no_grad():
            age_pred, weights = model(ax_t, cor_t, sag_t)
            
        # Extract values
        ga_weeks = round(age_pred.item(), 2)
        w = weights[0].cpu().numpy()
        w_ax = round(float(w[0]) * 100)
        w_cor = round(float(w[1]) * 100)
        w_sag = round(float(w[2]) * 100)
        
        # Ensure percentages sum exactly to 100 due to rounding
        total = w_ax + w_cor + w_sag
        if total != 100:
            diff = 100 - total
            w_cor += diff # Add rounding diff to coronal (usually highest)

        return {
            "ga_weeks": ga_weeks,
            "weights": {
                "axial": w_ax,
                "coronal": w_cor,
                "sagittal": w_sag
            }
        }

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        print(f"Prediction failed: {e!r}")
        raise HTTPException(status_code=500, detail="The model could not process these images.")

@app.get("/api/health")
def health_check():
    return {"status": "ok", "model": "loaded", "device": str(device)}


# Serve the built website (npm run build -> dist/) from the same server.
# This goes last so the /api routes above take priority.
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
else:
    @app.get("/")
    def root():
        return {"status": "ok", "hint": "Run `npm run build` to serve the website here."}
