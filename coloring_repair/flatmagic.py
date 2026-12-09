"""Optional FlatMagic inference, using benchmark preprocessing."""
import sys
import torch
import cv2
import numpy as np
from pathlib import Path

def load_model(root, checkpoint=None):
    root=Path(root)
    sys.path.insert(0,str(root.resolve()))
    from flatting.unet import UNet
    if checkpoint is None:
        checkpoint=root/'flatting/checkpoints/base_512/CP_epoch3201.pth'
        if not checkpoint.is_file():
            raise FileNotFoundError(f'FlatMagic checkpoint not found: {checkpoint}. See README.md.')
    model=UNet(in_channels=1,out_channels=1,bilinear=True)
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    model.load_state_dict({k.removeprefix('module.'):v for k,v in state.items()})
    return model.cpu().eval()

@torch.inference_mode()
def predict_flatmagic(image, model, size=512):

    ys, xs = np.where(image < 220)

    if len(xs) == 0:
        return np.full_like(image, 255)

    # Bounding box
    y1, y2 = ys.min(), ys.max() + 1
    x1, x2 = xs.min(), xs.max() + 1

    crop = image[y1:y2, x1:x2]

    h, w = crop.shape
    scale = size / min(h, w)

    resized = cv2.resize(
        crop,
        (round(w * scale), round(h * scale)),
        interpolation=cv2.INTER_AREA
    )

    # Normalize pixels to [-1, 1]
    normalized = resized.astype(np.float32) / 127.5 - 1

    tensor = torch.from_numpy(
        normalized
    )[None, None].to(next(model.parameters()).device)

    prediction = model(tensor)

    prediction = prediction[0, 0].cpu().numpy()

    # Convert model output to grayscale
    prediction = np.clip(
        (prediction + 1) / 2, 0, 1
    )

    prediction = (prediction * 255).astype(np.uint8)

    prediction = cv2.resize(
        prediction,
        (w, h),
        interpolation=cv2.INTER_LINEAR
    )

    # Restore original image dimensions
    result = np.full_like(image, 255)
    result[y1:y2, x1:x2] = prediction

    return result
