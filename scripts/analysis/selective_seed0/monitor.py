import csv, subprocess, time
from pathlib import Path
out=Path('/workspace/SmoothIE_project/outputs/smoothie_analysis/selective_seed0')
with (out/'resource_samples.csv').open('a',buffering=1) as f:
    while not (out/'results.json').exists():
        data=subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used,power.draw','--format=csv,noheader,nounits'],text=True)
        for line in data.splitlines():f.write(f'{time.time()},{line}\n')
        time.sleep(10)
