import sys
from pathlib import Path


# Allow direct `pytest` runs from the repository root without requiring
# an editable install first.
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
