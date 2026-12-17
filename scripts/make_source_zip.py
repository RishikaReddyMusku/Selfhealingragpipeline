"""Create a source-only ZIP without secrets, virtualenvs, caches, or build artifacts."""

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT.parent / f"{ROOT.name}-source.zip"

EXCLUDED_DIRS = {
    ".git",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".idea",
    ".vscode",
    "node_modules",
    "dist",
    "build",
    ".next",
    "htmlcov",
}
EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".log"}
EXCLUDED_FILES = {".env", ".DS_Store", "Thumbs.db"}
EXCLUDED_DIR_NAMES = {"*.egg-info"}


def should_exclude(path: Path) -> bool:
    relative = path.relative_to(ROOT)
    if any(part in EXCLUDED_DIRS for part in relative.parts):
        return True
    if relative.parts[:2] in {("data", "index"), ("data", "vector_store")}:
        return True
    if any(part.endswith(".egg-info") for part in relative.parts):
        return True
    if path.name in EXCLUDED_FILES or path.suffix in EXCLUDED_SUFFIXES:
        return True
    if path.name.startswith(".env.") and path.name != ".env.example":
        return True
    return path.name.endswith(".egg-info")


def main() -> None:
    with zipfile.ZipFile(OUTPUT, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(ROOT.rglob("*")):
            if path.is_file() and not should_exclude(path):
                archive.write(path, path.relative_to(ROOT))
    print(f"Created {OUTPUT}")


if __name__ == "__main__":
    main()
