import torch
from model import FetalAgeModel

model = FetalAgeModel()
model.load_state_dict(torch.load("best_fetal_model.pth", map_location='cpu'))
model.eval()

with torch.no_grad():
    x = torch.zeros((1, 2, 224, 224))
    pred, w = model(x, x, x)
    print(f"Prediction on zeros: {pred.item():.2f}")
    
    x = torch.ones((1, 2, 224, 224))
    pred, w = model(x, x, x)
    print(f"Prediction on ones: {pred.item():.2f}")
