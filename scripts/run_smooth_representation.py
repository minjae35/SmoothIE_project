"""Execute the locked preparation, caching, validation and seed-0 pilot."""
import argparse
from pathlib import Path
import yaml
from smooth_representation_data import OUT, prepare, cache

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',type=Path,default=Path('configs/smooth_representation_v1.yaml'))
    parser.add_argument('--stage',choices=['prepare','cache','check','pilot'],required=True)
    parser.add_argument('--shard',type=int,default=0)
    parser.add_argument('--shards',type=int,default=2)
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    lock=OUT/'config.lock.yaml'
    if not lock.exists() and args.stage=='prepare':
        with lock.open('xb') as f:f.write(args.config.read_bytes())
    if lock.read_bytes()!=args.config.read_bytes():raise ValueError('config differs from lock')
    cfg=yaml.safe_load(lock.read_text())
    if args.stage=='prepare':prepare(cfg)
    elif args.stage=='cache':cache(cfg,args.shard,args.shards)
    else:
        from smooth_representation_pilot import execute
        execute(cfg,args.stage)

if __name__=='__main__': main()
