"""Do not score MEF at its published 1120px feature resolution on the full NAVI panel.

A dense 336x336x768 map for 881 frames is about 290GB. The run was stopped
before any score file was written. The comparison that matches the locked
SmoothIE readout is evaluate.py at 336px / 24x24.
"""
raise SystemExit("official 1120 NAVI scoring was stopped and is not a result")
