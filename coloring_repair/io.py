from pathlib import Path
import cv2
import numpy as np


def read_gray(path):
    image = cv2.imdecode(np.fromfile(str(path),dtype=np.uint8),cv2.IMREAD_GRAYSCALE)
    if image is None:
        # Pillow can decode some formats unsupported by OpenCV (e.g. AVIF).
        from PIL import Image
        try:
            with Image.open(path) as source:
                image = np.array(source.convert("L"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"Cannot decode {path}; invalid or unsupported image") from exc
    return image


def write_png(path, image):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    ok,data=cv2.imencode('.png',image)
    if not ok:
        raise IOError(f"Cannot encode {path}")
    data.tofile(str(path))


def fill(image, labels, seed):
    x,y=seed
    if not (0<=y<labels.shape[0] and 0<=x<labels.shape[1]):
        raise ValueError("Seed is outside image")
    out=cv2.cvtColor(image,cv2.COLOR_GRAY2BGR)
    if labels[y,x]>0:
        out[labels==labels[y,x]]=(100,100,255)
    return out
