"""Evaluate track-guided SSL. Pass "development" for the development protocol."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from smoothie.track_guided_ssl.evaluate import main

if __name__ == "__main__":
    main()
