"""Validate and flatten the parameters OpenCV expects for marker pose."""
import numpy as np


def validate_pose_inputs(image, marker_id, marker_length, camera_matrix, dist_coeffs, dictionary_type):
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a numpy.ndarray")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must have shape (H, W, 3)")
    if not isinstance(marker_id, int) or marker_id < 0:
        raise ValueError("marker_id must be a non‑negative integer")
    if not isinstance(marker_length, (int, float, np.integer, np.floating)) or not np.isfinite(marker_length) or marker_length <= 0:
        raise ValueError("marker_length must be a positive, finite number")
    if not isinstance(camera_matrix, np.ndarray) or camera_matrix.shape != (3, 3):
        raise ValueError("camera_matrix must be a numpy.ndarray of shape (3, 3)")
    if not np.issubdtype(camera_matrix.dtype, np.number) or not np.isfinite(camera_matrix).all():
        raise ValueError("camera_matrix must contain only numeric, finite values")
    if not isinstance(dist_coeffs, np.ndarray):
        raise TypeError("dist_coeffs must be a numpy.ndarray")
    dist_coeffs = np.asarray(dist_coeffs).reshape(-1)
    if dist_coeffs.size < 4:
        raise ValueError("dist_coeffs must contain at least 4 elements")
    if not np.issubdtype(dist_coeffs.dtype, np.number) or not np.isfinite(dist_coeffs).all():
        raise ValueError("dist_coeffs must contain only numeric, finite values")
    if not isinstance(dictionary_type, int):
        raise TypeError("dictionary_type must be an int constant from cv2.aruco")
    return dist_coeffs
