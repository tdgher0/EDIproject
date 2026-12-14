"""Build MiDaS Small without nested network lookups from Torch Hub."""
from pathlib import Path
from unittest.mock import patch

import torch

from .midas_assets import model_weights, source_tree


def build_midas():
    cache = Path(torch.hub.get_dir())
    midas = source_tree(
        cache, "intel-isl_MiDaS_master", "isl-org/MiDaS",
        "454597711a62eabcbf7d1e89f3fb9f569051ac9b",
    )
    encoder = source_tree(
        cache, "rwightman_gen-efficientnet-pytorch_master", "rwightman/gen-efficientnet-pytorch",
        "771ce082b2ce6d033f55b3d47c1f77389ad3c180",
    )
    transforms = torch.hub.load(str(midas), "transforms", source="local")
    from midas import blocks

    def local_encoder(_pretrained, exportable=False):
        # The complete MiDaS checkpoint supplies the encoder's trained weights.
        backbone = torch.hub.load(
            str(encoder), "tf_efficientnet_lite3", source="local",
            pretrained=False, exportable=exportable,
        )
        return blocks._make_efficientnet_backbone(backbone)

    with patch.object(blocks, "_make_pretrained_efficientnet_lite3", local_encoder):
        model = torch.hub.load(str(midas), "MiDaS_small", source="local", pretrained=False)
    weights = torch.load(model_weights(cache), map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    return model, transforms.small_transform
