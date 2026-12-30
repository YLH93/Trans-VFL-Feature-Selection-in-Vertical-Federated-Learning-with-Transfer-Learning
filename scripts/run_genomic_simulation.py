"""Run the Trans-VFL genomic study directly from a repository checkout."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from trans_vfl.cli import main


if __name__ == "__main__":
    main("genomic")
