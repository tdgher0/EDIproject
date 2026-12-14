"""Report area-error metrics for each tested calibration factor."""
import numpy as np


def print_sensitivity(results, factor_for):
    print("Change    Factor       MAE(m2)    MAPE(%)    RMSE(m2)    R2")
    for change, values in results.items():
        if not values:
            print(f"{change:+4d}%    {factor_for(change):8.2f}    no valid samples")
            continue
        predicted, truth = np.asarray(values).T
        error = np.abs(predicted - truth)
        mse = np.mean(error ** 2)
        variance = np.var(truth)
        r2 = 1 - mse / variance if variance else float("nan")
        print(f"{change:+4d}%    {factor_for(change):8.2f}    {error.mean():8.4f}    "
              f"{np.mean(error / truth) * 100:8.2f}    {np.sqrt(mse):9.4f}    {r2:7.4f}")
