"""Find the requested ArUco marker and estimate its metric camera pose."""
from typing import Tuple

import cv2
import numpy as np

from .aruco_inputs import validate_pose_inputs


def detect_and_estimate_pose(
    image: np.ndarray,
    marker_id: int,
    marker_length: float,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    dictionary_type: int = cv2.aruco.DICT_4X4_50,
) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Return rotation, translation, distance in metres and image corners."""
    distortion = validate_pose_inputs(
        image, marker_id, marker_length, camera_matrix, dist_coeffs, dictionary_type,
    )
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(dictionary_type))
    corners, ids, _ = detector.detectMarkers(image)
    if ids is None or len(ids) == 0:
        raise ValueError("no markers detected in the image")
    matches = np.flatnonzero(ids == marker_id)
    if matches.size == 0:
        raise ValueError(f"marker ID {marker_id} not found in the image")
    image_corners = corners[matches[0]].reshape(4, 2).astype(np.float32)
    half = marker_length / 2.0
    # Match OpenCV's clockwise corner order, starting at the top left.
    world_corners = np.array([
        [-half, -half, 0], [half, -half, 0], [half, half, 0], [-half, half, 0],
    ], dtype=np.float32)
    success, rotation, translation = cv2.solvePnP(
        world_corners, image_corners, camera_matrix, distortion, flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        raise RuntimeError("solvePnP failed to find a valid pose")
    return rotation, translation, float(np.linalg.norm(translation)), image_corners
