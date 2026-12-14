"""Install missing production checkpoints from the project's GitHub release."""
from hashlib import file_digest
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from threading import Lock
from urllib.request import urlopen

_RELEASE = "https://github.com/tdgher0/EDIproject/releases/download/v1.0.0/"
_NAMES = {"wall": "best_model.pt", "opening": "opening_augmented_best_model.pt"}
_DIGESTS = {
    "wall": "50c0b45a76c2fbdf9340aaa71166238ccd34456d637d85f3297e206e0600f458",
    "opening": "2646e3834c4ff81b2fb2d4a781fb97401e2f6de151c185b30adfd5a5adb09cee",
}
_DOWNLOAD_LOCK = Lock()


def release_checkpoints(directory: Path) -> tuple[Path, Path]:
    """Use local weights when present and fetch missing ones once per process."""
    directory.mkdir(parents=True, exist_ok=True)
    with _DOWNLOAD_LOCK:
        for kind, name in _NAMES.items():
            path = directory / name
            if not path.is_file():
                _download(path, _DIGESTS[kind])
    return directory / _NAMES["wall"], directory / _NAMES["opening"]


def _download(path: Path, expected_digest: str) -> None:
    """Verify the download before publishing it at the checkpoint path."""
    temporary = NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False)
    candidate = Path(temporary.name)
    try:
        with temporary, urlopen(_RELEASE + path.name, timeout=90) as source:
            copyfileobj(source, temporary, length=1024 * 1024)
        with candidate.open("rb") as handle:
            if file_digest(handle, "sha256").hexdigest() != expected_digest:
                raise OSError(f"Checkpoint checksum mismatch for {path.name}")
        candidate.replace(path)
    finally:
        candidate.unlink(missing_ok=True)
