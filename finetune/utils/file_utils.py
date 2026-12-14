import shutil
from pathlib import Path
from typing import List, Union

from accelerate.logging import get_logger

from finetune.constants import LOG_LEVEL, LOG_NAME


logger = get_logger(LOG_NAME, LOG_LEVEL)


def find_files(directory: Union[str, Path], prefix: str = "checkpoint") -> List[Path]:
    checkpoints = (
        path for path in Path(directory).glob(f"{prefix}-*")
        if path.name.removeprefix(f"{prefix}-").isdecimal()
        and path.is_dir() and not path.is_symlink()
    )
    return sorted(checkpoints, key=lambda path: int(path.name.rsplit("-", 1)[1]))


def delete_files(dirs: Union[str, List[str], Path, List[Path]]) -> None:
    if not isinstance(dirs, list):
        dirs = [dirs]
    dirs = [Path(d) if isinstance(d, str) else d for d in dirs]
    logger.info(f"Deleting files: {dirs}")
    for dir in dirs:
        if not dir.exists():
            continue
        shutil.rmtree(dir, ignore_errors=True)


def string_to_filename(s: str) -> str:
    return (
        s.replace(" ", "-")
        .replace("/", "-")
        .replace(":", "-")
        .replace(".", "-")
        .replace(",", "-")
        .replace(";", "-")
        .replace("!", "-")
        .replace("?", "-")
    )
