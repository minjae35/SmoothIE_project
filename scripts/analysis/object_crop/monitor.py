"""Record storage and container pressure until the dataset audit completes."""
import json
import time
from common import OUT,MANIFEST,budget
with (OUT/'resources.jsonl').open('a',buffering=1) as f:
    while not (OUT/'training_data_qc.json').exists():
        s=budget(0);s["sealed_shards"]=len(list((MANIFEST/'shards').glob('*.json')))
        print(json.dumps(s),file=f);time.sleep(10)
