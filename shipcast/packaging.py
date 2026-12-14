"""Copy (or move) the project into a dedicated ``Commit2Cast`` folder and verify it there.

Only known project entries are copied, so unrelated files in the workspace are never touched.
Excluded: ``.venv``, ``__pycache__``, ``.git``, ``.pytest_cache``, ``*.db`` (unless
``include_db``), staged media (unless ``include_media``) and ``.env`` (secrets).
"""

from __future__ import annotations

import fnmatch
import os
import shutil
import subprocess
import sys
from pathlib import Path

from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FOLDER_NAME = "Commit2Cast"

PROJECT_ENTRIES = (
    "pyproject.toml", "uv.lock", "README.md", ".python-version", ".gitignore", ".env.example",
    "shipcast", "tests", "scripts", "data", "media_staging",
)
ALWAYS_EXCLUDE = (
    ".venv", "__pycache__", ".git", ".pytest_cache", ".ruff_cache", ".mypy_cache",
    "*.pyc", ".env", "*.db-journal", "*.db-wal", "*.db-shm",
)


class PackageReport(BaseModel):
    source: str
    destination: str
    copied: list[str] = Field(default_factory=list)
    skipped: list[str] = Field(default_factory=list)
    moved: bool = False
    verify_log: list[str] = Field(default_factory=list)
    verified: bool | None = None


def _excluded(rel: Path, is_dir: bool, include_db: bool, include_media: bool) -> bool:
    name = rel.name
    patterns = list(ALWAYS_EXCLUDE)
    if not include_db:
        patterns.append("*.db")
    if any(fnmatch.fnmatch(name, p) for p in patterns):
        return True
    parts = rel.parts
    if not include_media and len(parts) >= 2 and parts[0] == "media_staging" and name != ".gitkeep":
        return True
    if not include_db and len(parts) >= 2 and parts[0] == "data" and name != ".gitkeep" and not is_dir:
        return True
    return False


def package_folder(
    dest: str | os.PathLike[str] | None = None,
    *,
    source: str | os.PathLike[str] | None = None,
    include_db: bool = False,
    include_media: bool = False,
    move: bool = False,
    overwrite: bool = False,
    verify: str = "tests",  # "none" | "imports" | "tests"
) -> PackageReport:
    src = Path(source or PROJECT_ROOT).resolve()
    dst = Path(dest).resolve() if dest else (src / DEFAULT_FOLDER_NAME)
    if dst == src:
        raise ValueError("destination is the project root itself")
    if dst.exists() and any(dst.iterdir()):
        if not overwrite:
            raise FileExistsError(f"{dst} exists and is not empty (use --overwrite)")
        if not (dst / "pyproject.toml").exists():
            raise FileExistsError(f"refusing to overwrite {dst}: it is not a previous package")
        shutil.rmtree(dst)
    report = PackageReport(source=str(src), destination=str(dst))

    for entry in PROJECT_ENTRIES:
        path = src / entry
        if not path.exists():
            continue
        if path.is_file():
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dst / entry)
            report.copied.append(entry)
            continue
        for root, dirs, files in os.walk(path):
            root_p = Path(root)
            if root_p.resolve() == dst or dst in root_p.resolve().parents:
                dirs[:] = []
                continue
            rel_root = root_p.relative_to(src)
            kept = []
            for d in dirs:
                if _excluded(rel_root / d, True, include_db, include_media) or (root_p / d).resolve() == dst:
                    report.skipped.append(str(rel_root / d))
                else:
                    kept.append(d)
            dirs[:] = kept
            (dst / rel_root).mkdir(parents=True, exist_ok=True)
            for f in files:
                rel = rel_root / f
                if _excluded(rel, False, include_db, include_media):
                    report.skipped.append(str(rel))
                    continue
                shutil.copy2(root_p / f, dst / rel)
                report.copied.append(str(rel))

    if verify != "none":
        report.verified = _verify(dst, verify, report.verify_log)

    if move:
        if report.verified is False:
            report.verify_log.append("move aborted: verification failed, originals kept")
        else:
            for rel in report.copied:  # only remove what was copied (and verified)
                p = src / rel
                if p.is_file():
                    p.unlink()
            for entry in PROJECT_ENTRIES:
                p = src / entry
                if p.is_dir():
                    _prune_empty(p)
            report.moved = True
    return report


def _prune_empty(path: Path) -> None:
    for root, dirs, _ in os.walk(path, topdown=False):
        for d in dirs:
            child = Path(root) / d
            if child.name in ("__pycache__", ".pytest_cache"):
                shutil.rmtree(child, ignore_errors=True)
            elif child.is_dir() and not any(child.iterdir()):
                child.rmdir()
    if path.is_dir() and not any(path.iterdir()):
        path.rmdir()


def _verify(dst: Path, level: str, log: list[str]) -> bool:
    env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT")}
    env.pop("SHIPCAST_DB_PATH", None)
    uv = shutil.which("uv")
    if uv:
        steps = [[uv, "sync", "--quiet"],
                 [uv, "run", "python", "-c",
                  "import shipcast.app, shipcast.publishers.registry, shipcast.cli; print('imports ok')"]]
        if level == "tests":
            steps.append([uv, "run", "pytest", "-p", "no:cacheprovider"])
    else:  # fall back to the current interpreter with the copy on sys.path
        env["PYTHONPATH"] = str(dst)
        steps = [[sys.executable, "-c", "import shipcast.app; print('imports ok')"]]
        if level == "tests":
            steps.append([sys.executable, "-m", "pytest", "-p", "no:cacheprovider"])
    for cmd in steps:
        proc = subprocess.run(cmd, cwd=dst, env=env, capture_output=True, text=True, check=False)
        tail = (proc.stdout + proc.stderr).strip().splitlines()[-3:]
        log.append(f"$ {' '.join(Path(c).name if i == 0 else c for i, c in enumerate(cmd))} -> exit {proc.returncode}")
        log.extend(f"  {line}" for line in tail)
        if proc.returncode != 0:
            return False
    return True
