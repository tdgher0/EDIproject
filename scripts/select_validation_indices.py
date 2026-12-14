"""Write the fixed 100-image SUN RGB-D validation subset."""
from pathlib import Path

if __package__:
    from .wall_validation.sensor_sampling import is_wall_containing, select_by_sensor
    from .wall_validation.sunrgbd import load_metadata
else:
    from wall_validation.sensor_sampling import is_wall_containing, select_by_sensor
    from wall_validation.sunrgbd import load_metadata

ROOT = Path(__file__).resolve().parents[1]


def main():
    metadata = load_metadata(ROOT / "SUNRGBDtoolbox/SUNRGBDtoolbox/Metadata/SUNRGBDMeta.mat")
    selected = select_by_sensor(metadata, ROOT / "data/raw/sunrgbd_labels")
    indices = sorted(index for group in selected.values() for index in group)
    if len(set(indices)) != 100:
        raise RuntimeError("Selected indices are not unique or count is not 100")
    output = ROOT / "outputs/validation/validation_indices_100.txt"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(f"{index}\n" for index in indices), encoding="utf-8")
    for sensor, group in sorted(selected.items()):
        print(f"{sensor}: {group}")
    print(f"\nTotal selected indices: {len(indices)}\nIndices written to: {output}")


if __name__ == "__main__":
    main()
