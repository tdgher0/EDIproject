"""Calculate overlap and classification metrics for a binary mask."""
def binary_metrics(pred, target):
    """Use 1.0 for any metric whose denominator is zero."""
    pred, target = pred.int(), target.int()
    intersection = (pred & target).sum().item()
    union = (pred | target).sum().item()
    predicted = pred.sum().item()
    actual = target.sum().item()
    return (
        intersection / union if union else 1.0,
        2 * intersection / (predicted + actual) if predicted + actual else 1.0,
        intersection / predicted if predicted else 1.0,
        intersection / actual if actual else 1.0,
    )
