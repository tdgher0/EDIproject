"""U-Net with a ResNet-34 encoder shared by wall and opening segmentation."""
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn

__all__ = ["UNetResNet34"]


class UNetResNet34(nn.Module):
    """Emit one channel for walls or multiple channels for opening classes."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.model = smp.Unet(
            encoder_name="resnet34",
            encoder_weights="imagenet" if pretrained else None,
            in_channels=in_channels,
            classes=out_channels,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw logits for use by the loss or the inference threshold."""
        return self.model(x)
