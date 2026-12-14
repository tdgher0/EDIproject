"""Cache pinned upstream source and verified MiDaS Small weights."""
from hashlib import file_digest
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

_BASE = "https://codeload.github.com/"
_WEIGHTS = "midas_v21_small_256.pt"
_WEIGHT_URL = "https://github.com/isl-org/MiDaS/releases/download/v2_1/" + _WEIGHTS
_WEIGHT_SHA256 = "70d6b9c891758c67f974a6097fb0c608c7ee67fb81ac3e5588847d5596d56fca"


def source_tree(cache, folder, repository, revision):
    destination = cache / folder
    if not (destination / "hubconf.py").is_file():
        cache.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=cache) as temporary:
            archive = Path(temporary) / "source.zip"
            _retrieve(f"{_BASE}{repository}/zip/{revision}", archive)
            with ZipFile(archive) as source:
                root = source.namelist()[0].split("/")[0]
                source.extractall(temporary)
            (Path(temporary) / root).rename(destination)
    return destination


def model_weights(cache):
    destination = cache / "checkpoints" / _WEIGHTS
    if not destination.is_file():
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent) as temporary:
            candidate = Path(temporary) / _WEIGHTS
            _retrieve(_WEIGHT_URL, candidate)
            with candidate.open("rb") as handle:
                if file_digest(handle, "sha256").hexdigest() != _WEIGHT_SHA256:
                    raise OSError("MiDaS checkpoint checksum mismatch")
            candidate.replace(destination)
    return destination


def _retrieve(url, destination):
    with urlopen(url, timeout=30) as response, destination.open("wb") as handle:
        copyfileobj(response, handle, length=1024 * 1024)
