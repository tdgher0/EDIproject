"""Read estimation settings and merge validated per-run overrides."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

_DEFAULT_FIELDS = ("coats", "wastage_percent")
_LITRE_FIELDS = (*_DEFAULT_FIELDS, "coverage_m2_per_litre", "price_per_litre")
_FIELDS = {
    "paint": _LITRE_FIELDS,
    "primer": _LITRE_FIELDS,
    "putty": (*_DEFAULT_FIELDS, "coverage_m2_per_kg", "price_per_kg"),
    "labour": ("rate_per_m2",),
}


@lru_cache(maxsize=16)
def _read_config(path, modified_ns, size):
    """Include metadata in the cache key so config edits are picked up."""
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Estimation config must contain a mapping")
    return config


def load_estimation_config(path, overrides):
    path = Path(path).resolve()
    metadata = path.stat()
    defaults = _read_config(path, metadata.st_mtime_ns, metadata.st_size)
    config = {name: defaults[name].copy() for name in _FIELDS}
    for name, fields in _FIELDS.items():
        override = overrides[name]
        if override is None:
            continue
        if not isinstance(override, dict):
            raise TypeError(f"{name}_overrides must be a dict")
        for field in override.keys() & set(fields):
            value = override[field]
            if not isinstance(value, (int, float, np.integer, np.floating)):
                raise TypeError(f"{name}_overrides[{field}] must be numeric")
            if not np.isfinite(value):
                raise ValueError(f"{name}_overrides[{field}] must be finite")
            config[name][field] = value
    return config
