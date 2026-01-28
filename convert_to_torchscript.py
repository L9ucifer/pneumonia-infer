import torch
from torchvision import models

# Path to your trained PyTorch model (.pth)
PTH_PATH = "efficientnet_b0_best.pth"

# Path for TorchScript output (.pt)
PT_PATH = "efficientnet_b0_best.pt"

print("Loading EfficientNet-B0 model...")
model = models.efficientnet_b0(weights=None)
model.classifier[1] = torch.nn.Linear(1280, 2)   # 2 classes: Normal / Pneumonia

model.load_state_dict(torch.load(PTH_PATH, map_location="cpu"))
model.eval()

print("Converting to TorchScript...")
example = torch.randn(1, 3, 224, 224)
traced = torch.jit.trace(model, example)

print("Saving TorchScript model...")
torch.jit.save(traced, PT_PATH)

print("\nDONE!")
print(f"TorchScript model saved to: {PT_PATH}")
