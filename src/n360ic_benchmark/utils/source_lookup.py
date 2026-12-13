from pathlib import Path


def source_lookup(source_folder_path: Path | str) -> dict:
    source_folder_path = Path(source_folder_path)
    return {f.stem: f.as_posix() for f in source_folder_path.rglob("*.png")}
