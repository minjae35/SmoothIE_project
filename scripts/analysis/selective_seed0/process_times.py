"""Capture OS process start times, including module imports and model initialization."""
from pathlib import Path
import json,time,os
out=Path('/workspace/SmoothIE_project/outputs/smoothie_analysis/selective_seed0')
boot=int(next(l for l in Path('/proc/stat').read_text().splitlines() if l.startswith('btime ')).split()[1])
events={}
while len(events)<5:
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            cmd=proc.joinpath('cmdline').read_bytes().decode().split('\0')[:-1]
            if len(cmd)<3 or not cmd[0].endswith('python'):continue
            if cmd[1]=='scripts/analysis/selective_seed0/train.py':tag=cmd[2]
            elif cmd[1]=='scripts/analysis/selective_seed0/dev_eval.py':tag='eval_'+'_'.join(cmd[2:])
            else:continue
            tick=int(proc.joinpath('stat').read_text().split(') ')[1].split()[19]);t=boot+tick/os.sysconf('SC_CLK_TCK')
            if tag in ('control','local','global','eval_frozen_control_local','eval_global') and (tag not in events or t<events[tag]['launch']):
                events[tag]=dict(pid=int(proc.name),launch=t)
        except (OSError,ValueError):continue
    tmp=out/'process_times.tmp';tmp.write_text(json.dumps(events,indent=1));tmp.replace(out/'process_times.json')
    if len(events)<5:time.sleep(3)
