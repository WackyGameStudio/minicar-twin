"""Repository paths shared by the MiniCar Twin tools."""

from pathlib import Path

# python/src/minicar_twin/paths.py -> repository root
REPO_ROOT = Path(__file__).resolve().parents[3]
TRACKS_DIR = REPO_ROOT / "tracks"
LAYOUTS_DIR = TRACKS_DIR / "layouts"
STYLES_DIR = TRACKS_DIR / "styles"
VEHICLES_DIR = REPO_ROOT / "vehicles"
DATA_DIR = REPO_ROOT / "data"
BAKED_TRACKS_DIR = DATA_DIR / "tracks"


def repo_relative(path: Path) -> str:
    """POSIX path relative to the repository root when possible (for metadata files)."""
    path = Path(path).resolve()
    try:
        return path.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.as_posix()
