"""Summarize calibrated depth error over valid pixels."""
import numpy as np


def calculate_metrics(predicted, ground_truth):
    error = predicted - ground_truth
    absolute = np.abs(error)
    relative = absolute / ground_truth
    return {
        "mae": float(np.mean(absolute)),
        "median_ae": float(np.median(absolute)),
        "rmse": float(np.sqrt(np.mean(error * error))),
        "mape": float(np.mean(relative) * 100),
        "median_ape": float(np.median(relative) * 100),
    }


def print_metrics(factor, predicted, ground_truth):
    metrics = calculate_metrics(predicted, ground_truth)
    print(f"factor={factor:.9f}\nvalid_pixels={len(predicted)}")
    for label, key in (("MAE", "mae"), ("MedianAE", "median_ae"), ("RMSE", "rmse")):
        print(f"{label}={metrics[key]:.6f}")
    print(f"MAPE={metrics['mape']:.4f}%\nMedianAPE={metrics['median_ape']:.4f}%")
