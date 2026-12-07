"""Convert the trained PyTorch model to ONNX for lightweight serving.

The web server runs the ONNX file with ONNX Runtime, which needs much less
memory than PyTorch, so the app fits on a free 512 MB server.

    python export_onnx.py                # reads best_fetal_model.pth, writes fetal_age.onnx
    python export_onnx.py --check a.jpg c.jpg s.jpg
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from model import FetalAgeModel

HERE = Path(__file__).resolve().parent


def export(weights: Path, out: Path) -> None:
    model = FetalAgeModel(pretrained_backbone=False)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.eval()

    dummy = torch.zeros(1, 2, 224, 224)
    torch.onnx.export(
        model,
        (dummy, dummy, dummy),
        out,
        input_names=["axial", "coronal", "sagittal"],
        output_names=["age_weeks", "plane_weights"],
        opset_version=17,
        dynamo=False,
    )
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


def compare(weights: Path, onnx_path: Path, images: list[str]) -> None:
    """Run the same images through PyTorch and ONNX Runtime and print both."""
    import onnxruntime as ort

    from inference import preprocess_image

    tensors = [preprocess_image(Path(p).read_bytes()) for p in images]

    model = FetalAgeModel(pretrained_backbone=False)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.eval()
    with torch.no_grad():
        t_age, t_w = model(*[torch.from_numpy(t) for t in tensors])

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    o_age, o_w = session.run(None, dict(zip(["axial", "coronal", "sagittal"], tensors)))

    print(f"PyTorch: {t_age.item():.4f} weeks, weights {np.round(t_w.numpy()[0], 4)}")
    print(f"ONNX:    {o_age.item():.4f} weeks, weights {np.round(o_w[0], 4)}")
    print(f"difference: {abs(t_age.item() - o_age.item()):.6f} weeks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=HERE / "best_fetal_model.pth", type=Path)
    parser.add_argument("--out", default=HERE / "fetal_age.onnx", type=Path)
    parser.add_argument("--check", nargs=3, metavar=("AXIAL", "CORONAL", "SAGITTAL"))
    args = parser.parse_args()
    if args.check:
        compare(args.weights, args.out, args.check)
    else:
        export(args.weights, args.out)
