"""Read and cache wall model input dimensions from YAML."""
from functools import lru_cache
from pathlib import Path

import yaml


def load_image_size(config_path="configs/model_config.yaml"):
    """Resolve the config path and invalidate its cached value on edits."""
    path = Path(config_path).resolve()
    return _read_image_size(path, path.stat().st_mtime_ns)


@lru_cache(maxsize=8)
def _read_image_size(path, modified_ns):
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    try:
        size = config["train"]["image_size"]
    except (TypeError, KeyError) as error:
        raise ValueError("Could not find 'image_size' in the configuration.") from error
    if not isinstance(size, (list, tuple)) or len(size) != 2:
        raise ValueError("Could not find 'image_size' in the configuration.")
    return int(size[0]), int(size[1])
