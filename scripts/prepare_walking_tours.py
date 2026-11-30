"""Extract stored Walking Tours frames that are already downloaded."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from smoothie.track_guided_ssl.data import prepare_available

if __name__ == "__main__":
    print("prepared", prepare_available())
