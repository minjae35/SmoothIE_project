"""Train one track-guided SSL arm."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from smoothie.track_guided_ssl.train import main

if __name__ == "__main__":
    main()
