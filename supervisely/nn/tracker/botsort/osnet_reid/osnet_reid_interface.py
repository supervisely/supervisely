import importlib
import pickle
from pathlib import Path
import cv2
import numpy as np
from packaging.version import InvalidVersion, Version
from .osnet import osnet_x1_0
from collections import OrderedDict
from supervisely import logger

try:
    # pylint: disable=import-error
    import torch
    from torch.nn import functional as F
except ImportError:
    logger.warning("torch is not installed, OSNet re-ID cannot be used.")


def _weights_only_is_safe(version: str) -> bool:
    """Whether torch.load(weights_only=True) of this torch version can read untrusted files.

    Fixed in 2.6.0: code execution, GHSA-53q9-r3pm-6pq6.
    Fixed in 2.10.0: memory corruption and code execution, GHSA-63cw-57p8-fm3p.
    Only 2.14.x, fixed in 2.15.0: reads files of the host, GHSA-v32g-mr63-3j83.
    """
    try:
        parsed = Version(version)
    except InvalidVersion:
        return False
    # a pre-release sorts before its release, so 2.10.0a0 and 2.15.0.dev1 are refused
    if Version("2.14.0.dev0") <= parsed < Version("2.15.0"):
        return False
    return parsed >= Version("2.10.0")


def _numpy_scalar_globals() -> list:
    """What torch.load needs to read numpy scalars such as np.float32(0.9)."""
    # numpy 1.26 has a numpy._core stub too, without multiarray: pick by the major version
    numpy_major = int(np.__version__.split(".")[0])
    multiarray = "numpy._core.multiarray" if numpy_major >= 2 else "numpy.core.multiarray"
    scalar = importlib.import_module(multiarray).scalar
    allowed = [scalar, np.dtype]
    # a checkpoint names the scalar after the numpy that wrote it: numpy.core under numpy 1,
    # numpy._core under numpy 2; (object, name) allows the other one
    allowed += [
        (scalar, f"{module}.multiarray.scalar") for module in ("numpy.core", "numpy._core")
    ]
    dtypes = getattr(np, "dtypes", None)  # numpy >= 1.25 pickles the dtype's class too
    if dtypes is not None:
        allowed += [
            getattr(dtypes, name)
            for name in ("Float16DType", "Float32DType", "Float64DType", "Int32DType", "Int64DType")
            if hasattr(dtypes, name)
        ]
    return allowed


class OsnetReIDModel:
    """OSNet re-identification model wrapper that extracts normalized appearance embeddings for detections."""

    def __init__(self, weights_path: Path = None, device: torch.device = torch.device("cpu"), half: bool = False):
        """
        :param weights_path: Path to weights.
        :type weights_path: Path
        :param device: Torch device.
        :type device: torch.device
        :param half: FP16.
        :type half: bool
        """
        self.device = device
        self.half = half
        self.input_shape = (256, 128)
        if weights_path is None:
            self.model = osnet_x1_0(num_classes=1000, loss='softmax', pretrained=True, use_gpu=device)
        else:
            self.model = osnet_x1_0(num_classes=1000, loss='softmax', pretrained=False, use_gpu=device)
            self.load_pretrained_weights(weights_path)
        self.model.to(self.device).eval()
        if self.half:
            self.model.half()

    def load_pretrained_weights(self, weight_path: Path):
        # the path comes from request settings: load it only where weights_only is safe
        if not _weights_only_is_safe(str(torch.__version__)):
            raise RuntimeError(
                f"Custom ReID weights need torch 2.10-2.13 or torch >= 2.15 to be loaded safely; "
                f"torch {torch.__version__} is installed, and its weights_only loading has known "
                f"vulnerabilities (GHSA-63cw-57p8-fm3p, GHSA-v32g-mr63-3j83) or does not exist. "
                f"Upgrade torch, or leave reid_weights empty to use the default weights."
            )
        try:
            # torchreid saves numpy scalars (rank1) next to the state_dict; allow those and
            # nothing else
            with torch.serialization.safe_globals(_numpy_scalar_globals()):
                checkpoint = torch.load(weight_path, map_location=self.device, weights_only=True)
        except pickle.UnpicklingError as e:
            # the path comes from request settings: never fall back to a full pickle load
            raise RuntimeError(
                f"ReID weights {weight_path} must be a plain state_dict (or a dict with a "
                f"'state_dict' key) of tensors, saved by torch >= 1.6; re-save the checkpoint as "
                f"torch.save(checkpoint['state_dict'], path). {e}"
            ) from e
        state_dict = checkpoint.get("state_dict", checkpoint)
        model_dict = self.model.state_dict()

        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            key = k[7:] if k.startswith("module.") else k
            if key in model_dict and model_dict[key].size() == v.size():
                new_state_dict[key] = v

        model_dict.update(new_state_dict)
        self.model.load_state_dict(model_dict)

    def get_features(self, xyxys, img: np.ndarray):
        if xyxys.size == 0:
            return np.empty((0, 512))

        crops = self._get_crops(xyxys, img)
        with torch.no_grad():
            features = self.model(crops)
            features = F.normalize(features, dim=1).cpu().numpy()

        return features

    def _get_crops(self, xyxys, img):
        h, w = img.shape[:2]
        crops = []

        for box in xyxys:
            x1, y1, x2, y2 = box.round().astype(int)
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            crop = cv2.resize(img[y1:y2, x1:x2], self.input_shape[::-1])
            crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            crop = crop.astype(np.float32) / 255.0
            crop = (crop - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
            crop = torch.from_numpy(crop).permute(2, 0, 1)
            crops.append(crop)

        batch = torch.stack(crops).to(self.device, dtype=torch.float16 if self.half else torch.float32)
        return batch


class OsnetReIDInterface:
    """Small facade around :class:`OsnetReIDModel` used by trackers to compute embeddings for detections."""

    def __init__(self, weights: Path, device: str = "cpu", fp16: bool = False):
        """
        :param weights: Path to weights.
        :type weights: Path
        :param device: Device string.
        :type device: str
        :param fp16: Use FP16.
        :type fp16: bool
        """
        self.device = torch.device(device)
        self.fp16 = fp16
        self.model = OsnetReIDModel(weights, self.device, half=fp16)

    def inference(self, image: np.ndarray, detections: np.ndarray) -> np.ndarray:
        if detections is None or np.size(detections) == 0:
            return np.zeros((0, 512), dtype=np.float32)  # пустой набор фичей

        xyxys = detections[:, 0:4]  # left, top, right, bottom
        features = self.model.get_features(xyxys, image)
        return features
