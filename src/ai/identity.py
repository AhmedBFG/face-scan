"""Identity check (milestone 7a, optional part): do two scans show the same person?

ArcFace is a face recognition network. It turns a 112x112 picture of a face into 512 numbers (an
"embedding") trained so that pictures of the same person point in nearly the same direction and
pictures of different people do not. The check is the cosine similarity of two embeddings (1 = same
direction, 0 = unrelated) against config.IDENTITY["min_similarity"].

ArcFace needs a photo and we have meshes, so it reuses the front render and the MediaPipe landmarks of
milestone 4 (src/metrics/landmarks.py): the render is rotated, scaled and cropped so that the eyes,
nose tip and mouth corners land where ArcFace expects them, exactly as face recognition pipelines do
with photos.

The network runs on the CPU through OpenCV (cv2.dnn), which is already installed: no new package, no
GPU. Nothing leaves this computer. Model: models/w600k_r50.onnx (see config.IDENTITY; licence:
non-commercial research only).

Limits: ArcFace was trained on photos with skin texture, eyes and hair. Our renders are one-colour
shaded surfaces, which is far from that, and the threshold was set on three heads only (README). A
"same person" result is weak evidence, a "different person" result is a reason to look, and neither
is proof. This is biometric identification: embeddings are never written to disk.
"""

from pathlib import Path

import cv2
import numpy as np

import config

# Where ArcFace expects, in its 112x112 input: the eye on the image left, the eye on the image right,
# the nose tip, the mouth corner on the left, the one on the right (InsightFace's standard template).
TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                     [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)
# MediaPipe landmark numbers of the same five points. An eye centre is the middle of its two corners
# (the iris landmarks are unreliable on renders with closed eyes).
POINTS = ((33, 133), (362, 263), (1, 1), (61, 61), (291, 291))
SIZE = 112

_net = None


class IdentityError(RuntimeError):
    """The identity check could not be run (no model file, face could not be cropped)."""


def _model():
    global _net
    if _net is None:
        path = Path(config.IDENTITY["model"])
        if not path.exists():
            raise IdentityError(f"ArcFace model not found: {path} (source and sha256 in config.IDENTITY)")
        _net = cv2.dnn.readNetFromONNX(str(path))
    return _net


def crop(landmarks):
    """The 112x112 RGB face picture ArcFace wants, cut from the front render of `landmarks`
    (a src.metrics.landmarks.Landmarks). Rotation + uniform scale + shift only: no stretching, so the
    proportions of the face are kept."""
    src = np.array([landmarks.pixels[list(pair)].mean(axis=0) for pair in POINTS], dtype=np.float32)
    matrix, _ = cv2.estimateAffinePartial2D(src, TEMPLATE, method=cv2.LMEDS)
    if matrix is None:
        raise IdentityError("the face could not be lined up with the ArcFace template")
    rgb = np.ascontiguousarray((landmarks.view.image * 255.0).round().astype(np.uint8))
    return cv2.warpAffine(rgb, matrix, (SIZE, SIZE))


def embedding(landmarks):
    """512 numbers describing the face, scaled to length 1 (so a dot product is the cosine)."""
    net = _model()
    # ArcFace was trained on pixel values scaled to -1..1
    net.setInput(cv2.dnn.blobFromImage(crop(landmarks), 1.0 / 127.5, (SIZE, SIZE), (127.5, 127.5, 127.5)))
    e = net.forward().reshape(-1).astype(float)
    return e / np.linalg.norm(e)


def similarity(landmarks_a, landmarks_b):
    """Cosine similarity of the two faces, -1..1. Raises IdentityError when it cannot be computed."""
    return float(embedding(landmarks_a) @ embedding(landmarks_b))
