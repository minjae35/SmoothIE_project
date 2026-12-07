"""Run a stage of the cross-view change study."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from smoothie.crossview_change.run_pipeline import main

if __name__ == "__main__":
    main()
