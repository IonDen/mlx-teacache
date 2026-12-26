"""Load a model's original weights, and record which weights mflux really read.

From mflux 0.25 a build with ``quantize=N`` and no ``model_path`` can load a pre-quantized ``mflux-community`` copy
while the model's config still names the original repo. Every script that measures a model therefore builds it as

    with watch_weights() as weights:
        flux = ZImage(quantize=8, model_config=config, model_path=original_repo(config))

and writes ``weights.record()`` into its chunk or report. Only mflux is imported, and only inside a function.
"""

import re
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

WEIGHTS_KEYS = ("weights_repo", "model_revision")
_COMMIT = re.compile(r"[0-9a-f]{40}")


def original_repo(model_config: Any) -> str:
    """The full repo id of the config's own checkpoint, to pass as ``model_path``.

    mflux reads an empty ``model_path`` as "not given", so a config without a name is refused."""
    name = model_config.model_name
    if not name:
        raise ValueError(f"the model config has no model_name: {name!r}")
    return str(name)


def _repo_and_commit(folder: Path) -> tuple[str | None, str | None]:
    """Read both from a Hub cache folder, ``models--<org>--<name>/snapshots/<commit>``; None for what it does not say."""
    repo_folder = folder.parent.parent.name
    if folder.parent.name != "snapshots" or not repo_folder.startswith("models--"):
        return None, None
    repo = repo_folder.removeprefix("models--").replace("--", "/")
    return repo, folder.name if _COMMIT.fullmatch(folder.name) else None


class WeightsRead:
    """The folders mflux resolved while a model was built."""

    def __init__(self) -> None:
        self.folders: set[Path] = set()

    def record(self) -> dict[str, str | None]:
        """The repo and the commit the weights came from. Both are None unless exactly one folder was read and it is a
        Hub snapshot (a local folder has no commit)."""
        only = next(iter(self.folders)) if len(self.folders) == 1 else Path()
        return dict(zip(WEIGHTS_KEYS, _repo_and_commit(only), strict=True))


@contextmanager
def watch_weights() -> Iterator[WeightsRead]:
    """Note every folder mflux resolves inside the block. Wrap one model build in it."""
    from mflux.models.common.resolution.path_resolution import PathResolution

    original = PathResolution.__dict__["resolve"]
    resolve = PathResolution.resolve
    weights = WeightsRead()

    def watched(*args: Any, **kwargs: Any) -> Any:
        folder = resolve(*args, **kwargs)
        if folder is not None:
            weights.folders.add(Path(folder))
        return folder

    PathResolution.resolve = staticmethod(watched)
    try:
        yield weights
    finally:
        PathResolution.resolve = original


def one_weights_record(chunks: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The one weights record every chunk carries, for the report built from them.

    Empty when no chunk has one (chunks written before the weights were recorded). Chunks that read different weights,
    or of which only some say what they read, are refused."""
    records = [{key: chunk[key] for key in WEIGHTS_KEYS if key in chunk} for chunk in chunks]
    different = [record for record in records if record != records[0]]
    if different:
        raise SystemExit(
            f"the chunks were measured on different weights ({records[0]} and {different[0]}); refusing to build one "
            "report. Move the chunks to the Trash for a fresh measurement."
        )
    return records[0] if records else {}
