# SPDX-License-Identifier: MIT
"""Keep downloaded assets and temporary outputs outside the tracked source."""
import os
from pathlib import Path

root = Path(__file__).resolve().parent
work = Path(os.environ.get("MPV_SR_WORK", root.parent / "work")).resolve()
work.mkdir(exist_ok=True, parents=True)
