"""Finds faces in drawn and photographed pictures (YOLOv8 nano, 11.5 MB, ONNX on CPU)."""

from functools import lru_cache

import numpy as np

# MIT licence. Pinned revision; model.onnx SHA-256 starts with fd860b650a437704.
REPOSITORY = "deepghs/anime_face_detection"
REVISION = "784dc4c0bb692351ddcdbe6131a050b17d3025d5"
FILE = "face_detect_v1.4_n/model.onnx"
INPUT_SIZE = 640


@lru_cache(maxsize=1)
def finder_model():
    from huggingface_hub import hf_hub_download
    import onnxruntime as ort

    from ruinedfooocus.features.image_processing.anime_tagger import _offline

    local = _offline()
    try:
        path = hf_hub_download(REPOSITORY, FILE, revision=REVISION, local_files_only=local)
    except Exception as error:
        if local:
            raise RuntimeError(
                "The face finder is not downloaded yet. Start once without --offline "
                "to download it (11.5 MB), or turn Refine faces off."
            ) from error
        raise
    return ort.InferenceSession(path, providers=["CPUExecutionProvider"])


def _overlap(box, others):
    left, top = np.maximum(box[0], others[:, 0]), np.maximum(box[1], others[:, 1])
    right, bottom = np.minimum(box[2], others[:, 2]), np.minimum(box[3], others[:, 3])
    shared = np.clip(right - left, 0, None) * np.clip(bottom - top, 0, None)
    areas = (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1])
    return shared / ((box[2] - box[0]) * (box[3] - box[1]) + areas - shared + 1e-6)


def boxes_from(output, scale, min_score=0.35):
    """[(left, top, right, bottom)] in picture pixels, largest first, from YOLO's
    [center x, center y, width, height, score] columns."""
    rows = output[0].T
    rows = rows[rows[:, 4] >= min_score]
    rows = rows[np.argsort(-rows[:, 4])]
    boxes = np.concatenate([rows[:, :2] - rows[:, 2:4] / 2, rows[:, :2] + rows[:, 2:4] / 2], 1)
    kept = []
    while len(boxes):
        kept.append(boxes[0] / scale)
        boxes = boxes[1:][_overlap(boxes[0], boxes[1:]) < 0.5]
    return sorted(
        (tuple(float(v) for v in box) for box in kept),
        key=lambda box: -(box[2] - box[0]) * (box[3] - box[1]),
    )


def find_faces(image, min_score=0.35):
    """Face boxes in a PIL picture, largest first."""
    from PIL import Image

    scale = INPUT_SIZE / max(image.size)
    size = [max(32, round(side * scale)) for side in image.size]
    canvas = Image.new("RGB", (INPUT_SIZE, INPUT_SIZE), (114, 114, 114))
    canvas.paste(image.convert("RGB").resize(size, Image.Resampling.BILINEAR), (0, 0))
    pixels = np.asarray(canvas, np.float32).transpose(2, 0, 1)[None] / 255
    session = finder_model()
    output = session.run(None, {session.get_inputs()[0].name: pixels})[0]
    return boxes_from(output, scale, min_score)
