"""Range-fetch only the locked held-out Toybox frames. Does not touch the full archive."""
import json
import struct
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path('/workspace/SmoothIE_project')
OUT = ROOT / 'outputs/smoothie_analysis/temporal_toybox_heldout'
PLAN = json.loads((OUT / 'download_plan.json').read_text())
PNG = Path('/dev/shm/toybox_heldout/png')
LOCAL = threading.local()


def session():
    if not hasattr(LOCAL, 'session'):
        LOCAL.session = requests.Session()
    return LOCAL.session


def fetch_range(start, stop):
    region = f'{start}-{stop - 1}'
    for attempt in range(8):
        try:
            with session().get(PLAN['url'], headers={'Range': 'bytes=' + region}, timeout=(15, 120)) as response:
                if response.status_code == 429:
                    time.sleep(min(90, int(response.headers.get('Retry-After', '15'))))
                    continue
                response.raise_for_status()
                if response.status_code != 206:
                    raise RuntimeError(f'range refused {response.status_code}')
                expected = f'bytes {region}/7645335415'
                if response.headers.get('Content-Range') != expected:
                    raise RuntimeError(response.headers.get('Content-Range'))
                buf = response.content
            if len(buf) != stop - start:
                raise RuntimeError(f'short read {len(buf)} != {stop - start}')
            return buf
        except requests.RequestException:
            if attempt == 7:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError('range retries exhausted')


def merged_spans(gap=1048576):
    items = sorted(PLAN['files'].items(), key=lambda kv: kv[1]['offset'])
    spans = []
    for name, info in items:
        start = info['offset']
        end = start + 30 + len(name) + 256 + info['comp']
        if spans and start <= spans[-1]['end'] + gap:
            spans[-1]['end'] = max(spans[-1]['end'], end)
            spans[-1]['files'].append(name)
        else:
            spans.append(dict(start=start, end=end, files=[name]))
    return spans


def ready(name):
    info = PLAN['files'][name]
    dest = PNG / Path(name).name
    return dest.is_file() and dest.stat().st_size == info['raw'] and zlib.crc32(dest.read_bytes()) == info['crc']


def one(span):
    if all(ready(name) for name in span['files']):
        return 0
    start = span['start']
    buf = fetch_range(start, span['end'])
    written = 0
    for name in span['files']:
        info = PLAN['files'][name]
        rel = info['offset'] - start
        if rel < 0 or rel + 30 > len(buf):
            raise RuntimeError(f'header outside span {name}')
        if buf[rel:rel + 4] != b'PK\x03\x04':
            raise RuntimeError(f'bad local header {name}')
        name_len, extra_len = struct.unpack_from('<HH', buf, rel + 26)
        got = buf[rel + 30:rel + 30 + name_len].decode()
        if got != name:
            raise RuntimeError(f'name mismatch {got} != {name}')
        data_at = rel + 30 + name_len + extra_len
        need = data_at + info['comp']
        if need > len(buf):
            more = fetch_range(start + len(buf), start + need)
            buf += more
        payload = buf[data_at:data_at + info['comp']]
        if info['method'] not in (0, 8):
            raise RuntimeError(f'unexpected method {info["method"]}')
        raw = zlib.decompress(payload, -15) if info['method'] == 8 else payload
        if zlib.crc32(raw) != info['crc'] or len(raw) != info['raw']:
            raise RuntimeError(f'crc failed {name}')
        dest = PNG / Path(name).name
        if dest.exists() and zlib.crc32(dest.read_bytes()) == info['crc']:
            continue
        dest.write_bytes(raw)
        written += len(raw)
    return written


def main():
    PNG.mkdir(parents=True, exist_ok=True)
    names = [Path(name).name for name in PLAN['files']]
    if len(names) != len(set(names)):
        raise SystemExit('frame basenames are not unique')
    spans = merged_spans()
    started = time.perf_counter()
    with ThreadPoolExecutor(3) as pool:
        sizes = list(pool.map(one, spans))
    missing = [name for name in PLAN['files'] if not ready(name)]
    if missing:
        raise SystemExit(f'missing {len(missing)} frames')
    elapsed = time.perf_counter() - started
    print(json.dumps(dict(frames=len(PLAN['files']), spans=len(spans),
                          wrote_bytes=sum(sizes), seconds=round(elapsed, 2))), flush=True)


if __name__ == '__main__':
    main()
