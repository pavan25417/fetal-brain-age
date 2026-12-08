"""Image checks and preprocessing shared by the server and the export script.

No PyTorch here, so the server can run with ONNX Runtime alone.
"""

import base64

import cv2
import numpy as np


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

def preprocess_image(image_bytes: bytes) -> np.ndarray:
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
    
    # 8. Add a batch dimension
    return stacked[np.newaxis].astype(np.float32)  # Shape: (1, 2, 224, 224)


def input_preview(stacked: np.ndarray) -> str:
    """The two model channels side by side (cropped MRI | Sobel edge map) as a PNG data URL."""
    mri, edges = stacked[0]
    pair = np.hstack([mri, edges])
    ok, png = cv2.imencode(".png", (pair * 255).clip(0, 255).astype(np.uint8))
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(png.tobytes()).decode("ascii")
