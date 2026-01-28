import torch
import torch.nn as nn
from collections import OrderedDict
import timm

# Build the same family used in training (timm EfficientNet-B0)
def build_model(num_classes: int = 1):
    # pretrained=False because we'll load your trained weights
    m = timm.create_model("efficientnet_b0", pretrained=False, num_classes=num_classes)
    return m

def _strip_module_prefix(sd: dict):
    return OrderedDict((k.replace("module.", ""), v) for k, v in sd.items())

def load_model(weights_path: str, device: torch.device):
    # Construct model with the right head (1 logit)
    model = build_model(num_classes=1)

    # Load whatever you saved: state_dict / model_state_dict / full model
    obj = torch.load(weights_path, map_location="cpu")

    if isinstance(obj, nn.Module):
        model = obj  # full model was saved
    else:
        # dict-like checkpoint
        sd = obj.get("state_dict") or obj.get("model_state_dict") or obj
        sd = _strip_module_prefix(sd)
        # timm EfficientNet uses names like conv_stem, blocks, classifier
        missing, unexpected = model.load_state_dict(sd, strict=False)
        # It's fine if the head shape differed previously; we set num_classes=1 above.

    model.to(device).eval()
    return model

@torch.inference_mode()
def predict(model, device, tensor):
    tensor = tensor.to(device)
    logits = model(tensor)                  # shape [1, 1]
    prob = torch.sigmoid(logits).item()     # P(pneumonia)
    label = "Pneumonia" if prob >= 0.5 else "Normal"
    confidence = prob if label == "Pneumonia" else (1 - prob)
    return {"label": label, "probability": prob, "confidence": confidence}
