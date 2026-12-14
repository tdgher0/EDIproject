"""Print wall validation metrics and write the per-scene CSV."""
import csv
from statistics import mean

HEADER = ("Index", "Sensor", "W", "H", "Pred Area (m2)", "GT Area (m2)", "Abs Error (m2)", "Pct Error (%)")
ROW_FORMAT = "{:<6} {:<10} {:>5} {:>5} {:>16} {:>16} {:>18} {:>14}"


def print_and_save(rows, output):
    print("\nValidation results:\n")
    print(ROW_FORMAT.format(*HEADER))
    for row in rows:
        numbers = [
            "-" if row[key] is None else f"{row[key]:.{digits}f}"
            for key, digits in (("pred_area", 4), ("gt_area", 4), ("abs_error", 4), ("pct_error", 2))
        ]
        print(ROW_FORMAT.format(row["index"], row["sensor_type"], row["width"], row["height"], *numbers))
    wall = [row for row in rows if row["gt_contains_wall"]]
    empty = [row for row in rows if not row["gt_contains_wall"]]
    print(f"\nNo-wall images: total {len(empty)}")
    print(f"Correctly predicted empty: {sum(not row['pred_contains_wall'] for row in empty)}")
    absolute = mean(row["abs_error"] for row in wall) if wall else 0.0
    percentage = mean(row["pct_error"] for row in wall) if wall else 0.0
    print(f"\nWall-containing images: mean absolute error {absolute:.4f} m2")
    print(f"Mean percentage error {percentage:.2f}%")
    if not rows:
        print("\nNo successful validation results to write.")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nResults written to {output}")
