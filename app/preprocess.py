from PIL import Image
import torch
from torchvision import transforms
import io

# ImageNet normalization (same as training)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

def load_and_preprocess(image_bytes: bytes):
    """
    Converts an uploaded image into a normalized tensor
    suitable for EfficientNet inference.
    """
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return tfm(img).unsqueeze(0)  # shape: [1, 3, 224, 224]
