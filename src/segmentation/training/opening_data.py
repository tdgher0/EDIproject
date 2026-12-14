"""Augment and resize opening labels without interpolating class IDs."""
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF

IMAGE_SIZE = (512, 512)


def train_transform(image, mask):
    """Apply the same random geometry to the photo and its class mask."""
    if torch.rand(1).item() < 0.5:
        image, mask = TF.hflip(image), TF.hflip(mask)
    angle = torch.empty(1).uniform_(-10, 10).item()
    image = TF.rotate(image, angle, interpolation=TF.InterpolationMode.BILINEAR)
    mask = TF.rotate(mask[None], angle, interpolation=TF.InterpolationMode.NEAREST)[0]
    return image, mask.long()


def resize_batch(images, masks, size):
    images = F.interpolate(images, size=size, mode="bilinear", align_corners=False)
    masks = F.interpolate(masks[:, None].float(), size=size, mode="nearest")[:, 0].long()
    return images, masks


def collate_fn(batch):
    """Resize variable-resolution samples before the loader stacks them."""
    pairs = [resize_batch(image[None], mask[None], IMAGE_SIZE) for image, mask in batch]
    images, masks = zip(*pairs)
    return torch.cat(images), torch.cat(masks)
