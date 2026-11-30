"""Сборка/пересборка демо-бандла для UI.

    .venv\\Scripts\\python.exe scripts\\build_demo_bundle.py --tag smoke
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.demo.bundle import DemoBundle, load_or_build  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="smoke")
    parser.add_argument("--force", action="store_true", help="пересобрать даже при наличии кэша")
    args = parser.parse_args()

    path = DemoBundle.path_for(args.tag)
    if args.force and path.exists():
        path.unlink()
    bundle = load_or_build(args.tag, rebuild=args.force)
    print("bundle ready:", path)
    print("stats:", bundle.stats)


if __name__ == "__main__":
    main()
