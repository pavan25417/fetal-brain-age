# Fetal Brain Age Detection from MRI

Estimates a fetus's **gestational age (19–42 weeks)** from three fetal brain MRI slices, one per plane (axial, coronal and sagittal). It started as my final-year research project at VIT.

**Live demo:** https://fetal-brain-age.onrender.com (free hosting: the first visit after a quiet spell takes about a minute to wake up, and each prediction takes a few seconds)

**Stack:** PyTorch · timm (ConvNeXt V2) · ONNX Runtime · OpenCV · FastAPI · Vite · Docker · hosted on Render, model on the [Hugging Face Hub](https://huggingface.co/pavan25417/fetal-brain-age)

## How it works

```
3 MRI slices (axial, coronal, sagittal)
   │
   ├─ check it looks like a brain MRI (grayscale, dark background, edge density)
   ├─ crop the brain region, resize to 224×224
   ├─ add a Sobel edge map → 2-channel input (MRI + edges)
   │
   ├─ shared ConvNeXt V2 Tiny encoder (one set of weights for all three planes)
   ├─ attention fusion: a small network scores each plane per patient (weights add to 100%)
   └─ regressor → age in weeks (sigmoid output scaled to 19–42)
```

- **Shared encoder.** All three planes go through the same ConvNeXt V2 Tiny, so the model learns one set of brain features instead of three separate ones. The first layer takes 2 channels: the MRI plus its edge map. Its starting weights were the average of ImageNet's RGB weights.
- **Attention fusion.** The model learns how much to trust each plane for each patient, and the app shows those weights. For example, coronal often gets the most weight.
- **Cropping.** During training, an Attention U-Net segmented the brain for cropping. This demo uses a simpler threshold-and-contour crop so it runs quickly on a free CPU server.

## Results (held-out test set)

| Dataset | 741 patients, split 518 / 111 / 112 (train / validation / test) |
|---|---|
| MAE | **1.02 weeks** (7.13 days) |
| R² | **0.93** |
| Within ±1 week | 62.5% of predictions |

## Serving with ONNX

The model was trained in PyTorch, but PyTorch needs about 550 MB of RAM just to serve it, which is more than a free 512 MB server allows. `backend/export_onnx.py` converts the trained weights to ONNX, and the web server runs that file with **ONNX Runtime** instead:

| | PyTorch | ONNX Runtime |
|---|---|---|
| Memory while serving | ~550 MB | ~270 MB idle, ~360 MB under load |
| Docker image | 1.6 GB | 0.6 GB |
| Prediction | 22.8453 weeks | 22.8453 weeks (difference < 0.00001) |

Both model files live on the Hugging Face Hub (they're 113 MB each, too large for GitHub). The server downloads `fetal_age.onnx` on first start.

## Run it

```bash
# with Docker
docker build -t fetal-brain-age .
docker run -p 7860:7860 fetal-brain-age
# open http://localhost:7860
```

```bash
# without Docker
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r backend/requirements.txt
npm install && npm run build          # builds the website into dist/
cd backend && uvicorn app:app --port 8000
```

To work on the model itself or re-export it, install `backend/requirements-train.txt`, then run `python export_onnx.py`. Use `--check a.jpg c.jpg s.jpg` to compare PyTorch and ONNX on three images.

For frontend work, run `npm run dev`. The Vite dev server forwards `/api` to port 8000.

## API

`POST /api/predict` takes form fields `axial`, `coronal` and `sagittal` (images, each under 10 MB):

```json
{ "ga_weeks": 32.93, "weights": { "axial": 35, "coronal": 26, "sagittal": 39 } }
```

`GET /api/health` returns `{"status": "ok"}`.

## Limits

This is a research demo, **not a medical device**. It works on 2D slices exported as images, not on full 3D MRI volumes. The image check uses simple rules, so it can be fooled.
