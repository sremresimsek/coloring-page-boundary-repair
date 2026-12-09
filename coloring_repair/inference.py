"""CPU inference using the same tiling and blending as the benchmark."""
import numpy as np

def predict_full_udf(image, session, tile_size=512, overlap=256):

    h, w = image.shape
    stride = tile_size - overlap

    padded = np.pad(
        image,
        ((0, max(0, tile_size - h)),
         (0, max(0, tile_size - w))),
        mode="edge"
    )

    ph, pw = padded.shape

    ys = list(range(0, ph - tile_size + 1, stride))
    xs = list(range(0, pw - tile_size + 1, stride))

    ys = sorted(set(ys + [ph - tile_size]))
    xs = sorted(set(xs + [pw - tile_size]))

    accumulator = np.zeros((ph, pw), dtype=np.float32)
    weights = np.zeros((ph, pw), dtype=np.float32)

    window = np.maximum(np.hanning(tile_size), 0.01)
    window = np.outer(window, window).astype(np.float32)

    for y in ys:
        for x in xs:

            tile = padded[y:y+tile_size, x:x+tile_size]

            normalized = 1.0 - tile.astype(np.float32) / 255.0
            model_input = normalized[None, None, :, :]

            prediction = session.run(
                None,
                {"tiles": model_input}
            )[0]

            udf_tile = prediction[0, 0] * 10.0

            accumulator[y:y+tile_size, x:x+tile_size] += (
                udf_tile * window
            )

            weights[y:y+tile_size, x:x+tile_size] += window

    full_udf = accumulator / weights

    return full_udf[:h, :w]

def load_session(path):
    import onnxruntime as ort
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
