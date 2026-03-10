from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path


def run(cmd: list[str], cwd: Path | None = None) -> None:
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def ensure_andes_repo(repo_dir: Path, branch: str, update: bool) -> None:
    if (repo_dir / ".git").exists():
        if update:
            run(["git", "-C", str(repo_dir), "pull", "--ff-only", "origin", branch])
        return
    repo_dir.parent.mkdir(parents=True, exist_ok=True)
    run(["git", "clone", "--depth", "1", "--branch", branch, "https://github.com/CURENT/andes.git", str(repo_dir)])


def copy_case_files(repo_dir: Path, out_dir: Path) -> list[Path]:
    src_dir = repo_dir / "andes" / "cases" / "wscc9"
    required = ["wscc9.xlsx", "wscc9.raw"]
    out_dir.mkdir(parents=True, exist_ok=True)

    copied: list[Path] = []
    for name in required:
        src = src_dir / name
        if not src.exists():
            raise FileNotFoundError(f"Missing official case file: {src}")
        dst = out_dir / name
        shutil.copy2(src, dst)
        copied.append(dst)
    return copied


def main() -> None:
    p = argparse.ArgumentParser(description="Fetch IEEE 9-bus (WSCC9) case files from the official ANDES repository.")
    p.add_argument("--repo-dir", default="docs/andes", help="Local path for the ANDES git repository")
    p.add_argument("--out-dir", default="cases", help="Output directory for copied case files")
    p.add_argument("--branch", default="master", help="ANDES git branch to clone/pull")
    p.add_argument("--update", action="store_true", help="If repo exists, run `git pull` before copying case files")
    args = p.parse_args()

    repo_dir = Path(args.repo_dir).resolve()
    out_dir = Path(args.out_dir).resolve()

    ensure_andes_repo(repo_dir, args.branch, args.update)
    copied = copy_case_files(repo_dir, out_dir)

    print("Fetched IEEE 9-bus files from official ANDES repo:")
    for path in copied:
        print(f"  {path}")


if __name__ == "__main__":
    main()
