import cv2
import numpy as np
import torch


def _select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


device = _select_device()

_model = torch.hub.load("intel-isl/MiDaS", "DPT_Hybrid", trust_repo=True)
_model.to(device)
_model.eval()

_transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
_transform = _transforms.dpt_transform


def predict_depth(rgb_frame: np.ndarray) -> np.ndarray:
    original_h, original_w = rgb_frame.shape[:2]

    input_tensor = _transform(rgb_frame).to(device)

    with torch.no_grad():
        prediction = _model(input_tensor)
        prediction = prediction.squeeze()

    depth = prediction.cpu().numpy()

    depth_min, depth_max = depth.min(), depth.max()
    if depth_max > depth_min:
        depth_normalized = (depth - depth_min) / (depth_max - depth_min) * 255.0
    else:
        depth_normalized = np.zeros_like(depth)

    return cv2.resize(
        depth_normalized.astype(np.float32),
        (original_w, original_h),
        interpolation=cv2.INTER_LINEAR,
    )
