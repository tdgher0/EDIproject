"""Compare predicted and annotated wall area on SUN RGB-D training images."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.wall_validation.report import print_and_save
from scripts.wall_validation.scene import score_scene
from scripts.wall_validation.sunrgbd import load_metadata

DEFAULT_CHECKPOINT = ROOT / "models/checkpoints/best_model.pt"


def main(*, checkpoint=DEFAULT_CHECKPOINT, depth_jump=0.025, count_missed=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("indices", nargs="*", type=int, default=[1, 903, 2000, 3000, 4000, 5285])
    parser.add_argument("--threshold", type=float, default=0.8)
    parser.add_argument("--checkpoint", type=Path, default=checkpoint)
    parser.add_argument("--depth-jump", type=float, default=depth_jump)
    parser.add_argument("--count-missed", action="store_true", default=count_missed)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/validation/wall_area_validation.csv")
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")
    if args.depth_jump < 0:
        parser.error("--depth-jump must be non-negative")

    metadata = load_metadata(ROOT / "SUNRGBDtoolbox/SUNRGBDtoolbox/Metadata/SUNRGBDMeta.mat")
    rows = []
    for index in args.indices:
        try:
            rows.append(score_scene(index, metadata, ROOT / "data/raw", args))
        except Exception as error:
            print(f"Error processing index {index}: {error}")
    print_and_save(rows, args.output)


if __name__ == "__main__":
    main()
