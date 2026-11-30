"""Computer-vision step: per-pixel land-cover classification + confidence.

Two engines behind one function, `segment(img)`:
  - a trained RandomForest (model.joblib, made by train_eval.py from YOUR labeled tiles), used when
    LZF_USE_MODEL=1 and the file exists;
  - a spectral-rule baseline (works on the synthetic scene only; not validated on real imagery).
Classes: 0 grass, 1 pavement, 2 water, 3 trees, 4 building.
"""
import os
import numpy as np
from scipy.ndimage import uniform_filter, median_filter

MODEL_PATH = os.getenv("LZF_MODEL", os.path.join(os.path.dirname(__file__), "model.joblib"))
_model = {"obj": None, "loaded": False}


def features(img: np.ndarray) -> np.ndarray:
    """HxWx4 uint8 (R,G,B,NIR) -> HxWxF float32 per-pixel features (spectral + local context)."""
    f = img.astype(np.float32)
    r, g, b, nir = f[..., 0], f[..., 1], f[..., 2], f[..., 3]
    ndvi = (nir - r) / (nir + r + 1e-6)
    bright = (r + g + b) / 3.0
    base = np.stack([r, g, b, nir, ndvi, bright], axis=-1)
    s5 = uniform_filter(base, size=(5, 5, 1))
    s15 = uniform_filter(base, size=(15, 15, 1))
    sq = uniform_filter(bright ** 2, size=15) - uniform_filter(bright, size=15) ** 2
    tex = np.sqrt(np.clip(sq, 0, None))[..., None]  # local texture
    return np.concatenate([s5, s15, tex], axis=-1).astype(np.float32)


def _load_model():
    if not _model["loaded"]:
        _model["loaded"] = True
        if os.path.exists(MODEL_PATH):
            import joblib
            _model["obj"] = joblib.load(MODEL_PATH)
    return _model["obj"]


def _segment_model(img, model):
    F = features(img)
    h, w, nf = F.shape
    step = 2  # predict at half resolution, then upsample (4x cheaper)
    small = F[::step, ::step].reshape(-1, nf)
    proba = model.predict_proba(small)
    cls_small = model.classes_[proba.argmax(1)].astype(np.uint8).reshape(F[::step, ::step].shape[:2])
    conf_small = proba.max(1).astype(np.float32).reshape(cls_small.shape)
    cls = np.kron(cls_small, np.ones((step, step), np.uint8))[:h, :w]
    conf = np.kron(conf_small, np.ones((step, step), np.float32))[:h, :w]
    return median_filter(cls, size=7), conf


def _segment_rules(img):
    f = uniform_filter(img.astype(np.float32), size=(5, 5, 1))
    r, g, b, nir = f[..., 0], f[..., 1], f[..., 2], f[..., 3]
    ndvi = (nir - r) / (nir + r + 1e-6)
    bright = (r + g + b) / 3.0
    scores = np.stack([
        np.clip(ndvi, 0, 1) * 1.0 + (nir > 185) * 0.6,
        (ndvi < 0.2) * (bright > 90) * (1.0 - np.abs(r - g) / 40.0),
        (nir < 40) * (bright < 70) * 1.5,
        np.clip(ndvi, 0, 1) * 1.0 + (nir <= 185) * (nir > 120) * 0.6,
        (ndvi < 0.2) * (bright > 90) * (r - b > 12) * 1.2,
    ], axis=-1)
    order = np.argsort(scores, axis=-1)
    best = order[..., -1].astype(np.uint8)
    top = np.take_along_axis(scores, order[..., -1:], -1)[..., 0]
    second = np.take_along_axis(scores, order[..., -2:-1], -1)[..., 0]
    conf = np.clip((top - second) / (np.abs(top) + 1e-6), 0, 1).astype(np.float32)
    return median_filter(best, size=7), conf


def model_in_use() -> bool:
    return os.getenv("LZF_USE_MODEL") == "1" and _load_model() is not None


def segment(img: np.ndarray, use_model=None):
    """Returns (class_map uint8, confidence float32 0-1)."""
    if use_model is None:
        use_model = os.getenv("LZF_USE_MODEL") == "1"
    model = _load_model() if use_model else None
    return _segment_model(img, model) if model is not None else _segment_rules(img)
