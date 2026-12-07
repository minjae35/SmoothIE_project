"""Fetch only sealed Toybox clip ranges and verify each selected PNG against the ZIP CRC."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import struct
import threading
import time
import zlib

import requests

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'outputs/smoothie_analysis/toybox_external'
CACHE = OUT / 'png'
LOCAL = threading.local()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest():
    lock = json.loads((OUT / 'lock.json').read_text())
    assert sha(OUT / 'manifest.json') == lock['manifest']
    assert sha(ROOT / 'docs/plans/toybox_external.md') == lock['protocol']
    return json.loads((OUT / 'manifest.json').read_text())


def path(name):
    return CACHE / Path(name).name


def valid_file(name, crc):
    file = path(name)
    return file.exists() and zlib.crc32(file.read_bytes()) == crc


def fetch(data, span):
    if all(valid_file(n, data['frames'][n][-1]) for n in span['files']):
        return 0
    if not hasattr(LOCAL, 'session'):
        LOCAL.session = requests.Session()
    start, stop = span['start'], span['end']
    region = f'{start}-{stop-1}'
    for attempt in range(6):
        try:
            with LOCAL.session.get(data['url'], params={'span': region}, headers={'Range': 'bytes='+region},
                                   stream=True, timeout=(15, 50)) as r:
                if r.status_code == 429:
                    time.sleep(min(60, int(r.headers.get('Retry-After', '12'))))
                r.raise_for_status()
                assert r.headers.get('Content-Range') == f"bytes {region}/{data['size']}" and r.status_code == 206
                buf = r.content
            break
        except requests.RequestException:
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)
    assert len(buf) == stop - start
    for name in span['files']:
        off, compressed, method, crc = data['frames'][name]
        p = off - start
        assert buf[p:p+4] == b'PK\x03\x04'
        nn, extra = struct.unpack_from('<HH', buf, p+26)
        assert buf[p+30:p+30+nn].decode() == name
        i = p+30+nn+extra
        assert method in (0, 8)
        payload = buf[i:i+compressed]
        raw = zlib.decompress(payload, -15) if method else payload
        assert zlib.crc32(raw) == crc
        path(name).write_bytes(raw)
    return len(buf)


if __name__ == '__main__':
    data = manifest()
    assert len({path(n) for n in data['frames']}) == len(data['frames'])
    CACHE.mkdir(exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        sizes = list(pool.map(lambda s: fetch(data, s), data['spans']))
    print('clip range bytes this invocation', sum(sizes), 'verified frames', len(data['frames']))
