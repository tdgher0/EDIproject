"""Export image-mask pairs into one training, validation or test split."""
from .sunrgbd_samples import save_pair


def load_image_numbers(image_dir):
    for path in sorted(image_dir.glob("img-*.jpg")):
        try:
            yield int(path.stem.split("-")[1])
        except (IndexError, ValueError):
            continue


def export_pairs(numbers, split, limit, output, mask_from_label, *, check_size=False):
    images, masks = output / "images", output / "masks"
    processed = 0
    for number in numbers:
        if limit > 0 and processed >= limit:
            break
        stem = f"img-{number:06d}"
        if (images / f"{stem}.jpg").exists() and (masks / f"{stem}.png").exists():
            print(f"Skipping existing sample {stem}")
        elif not save_pair(number, split, images, masks, mask_from_label, check_size=check_size):
            continue
        processed += 1
        print(f"Processed {split} sample {processed}")
    print(f"\nProcessed: {processed}\nImages: {images}\nMasks: {masks}")
