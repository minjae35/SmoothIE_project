"""Extract unused Toybox animal clips and sample every fifth frame."""
import json, re, subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path('/workspace/SmoothIE_project')
TAR = Path('/dev/shm/toybox_dl/animals.tar.gz')
EXPECTED = 36851712910
DEST = Path('/dev/shm/toybox_dl/frames')
META = ROOT / 'outputs/smoothie_analysis/temporal_toybox/clips.json'
HOLD = {
    'cat': {'02', '04', '07', '08', '14', '15', '16', '19', '20'},
    'duck': {'04', '05', '06', '12', '14', '15', '16', '19', '20'},
    'giraffe': {'01', '04', '06', '11', '12', '13', '15', '16', '19'},
    'horse': {'02', '04', '07', '09', '10', '12', '14', '17', '19'},
}
CATS = set(HOLD)
SKIP = ('absent', 'present', 'hodge')
KEEP = ('rx', 'ry', 'rz', 'tx', 'ty', 'tz', 'rotat', 'trans')
NAME = re.compile(r'(cat|duck|giraffe|horse)[^0-9](\d{2})', re.I)


def members():
    if TAR.stat().st_size != EXPECTED:
        raise SystemExit(f'archive incomplete: {TAR.stat().st_size} != {EXPECTED}')
    out = subprocess.check_output(['tar', '-tzf', str(TAR)], text=True)
    return [line for line in out.splitlines() if line and not line.endswith('/')]


def classify(path):
    low = path.lower()
    if not low.endswith('.mp4'):
        return None
    if any(word in low for word in SKIP):
        return None
    if not any(word in low for word in KEEP):
        return None
    found = [(item[0].lower(), item[1]) for item in NAME.findall(path)]
    if not found or any(item != found[-1] for item in found):
        return None
    category, number = found[-1]
    if category not in CATS or number in HOLD[category]:
        return None
    return category, number


def rows_from_selected(selected):
    rows = []
    for path in selected.read_text().splitlines():
        parsed = classify(path)
        if parsed is None:
            raise SystemExit(f'selected member failed the training filter: {path}')
        rows.append(dict(member=path, category=parsed[0], object_id=parsed[1]))
    return rows


def main():
    video_root = DEST.parent / 'videos'
    selected = DEST.parent / 'selected.txt'
    if selected.is_file():
        rows = rows_from_selected(selected)
        if rows and all((video_root / row['member']).is_file() and (video_root / row['member']).stat().st_size > 0 for row in rows):
            chosen = [row['member'] for row in rows]
        else:
            rows, chosen = None, None
    else:
        rows, chosen = None, None
    if rows is None:
        rows, chosen = [], []
        for path in members():
            parsed = classify(path)
            if parsed is None:
                continue
            chosen.append(path)
            rows.append(dict(member=path, category=parsed[0], object_id=parsed[1]))
    objects = {(row['category'], row['object_id']) for row in rows}
    categories = {row['category'] for row in rows}
    if len(categories) < 4 or len(objects) < 40:
        raise SystemExit(f'refuse training data: categories={sorted(categories)} objects={len(objects)} clips={len(rows)}')
    DEST.mkdir(parents=True, exist_ok=True)
    video_root = DEST.parent / 'videos'
    video_root.mkdir(parents=True, exist_ok=True)
    selected = DEST.parent / 'selected.txt'
    ready = all((video_root / path).is_file() and (video_root / path).stat().st_size > 0 for path in chosen)
    if not ready:
        selected.write_text('\n'.join(chosen) + '\n')
        subprocess.check_call(['tar', '-xzf', str(TAR), '-C', str(video_root), '--no-same-owner', '-T', str(selected)])
    clips = []

    def convert(row):
        video = video_root / row['member']
        folder = DEST / f"{row['category']}_{row['object_id']}" / Path(row['member']).stem
        folder.mkdir(parents=True, exist_ok=True)
        if not any(folder.glob('*.jpg')):
            subprocess.check_call([
                'ffmpeg', '-loglevel', 'error', '-i', str(video),
                '-vf', 'select=not(mod(n\\,5)),scale=336:336:flags=bilinear',
                '-vsync', 'vfr', str(folder / '%04d.jpg'),
            ])
        frames = sorted(folder.glob('*.jpg'))
        if len(frames) >= 8:
            return dict(category=row['category'], object_id=row['object_id'], frames=[str(p) for p in frames])
        return None

    with ThreadPoolExecutor(8) as pool:
        for item in pool.map(convert, rows):
            if item is not None:
                clips.append(item)
    objects = {(row['category'], row['object_id']) for row in clips}
    if len({row['category'] for row in clips}) < 4 or len(objects) < 40:
        raise SystemExit(f'refuse after sampling: objects={len(objects)} clips={len(clips)}')
    META.parent.mkdir(parents=True, exist_ok=True)
    META.write_text(json.dumps(dict(clips=clips, objects=len(objects), categories=4), indent=1))
    print(json.dumps(dict(clips=len(clips), objects=len(objects))), flush=True)


if __name__ == '__main__':
    main()
