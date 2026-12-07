"""Lock available secondary development views after training/reference-component exclusions."""
import hashlib
from collections import Counter
import json
from pathlib import Path
import numpy as np
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from eval_instance_aware_multiview import distant_four
from smoothie.data.abo import ROI_AZIMUTHS
from prepare_smooth_representation_main import DATA, DEST
from smooth_representation_data import AN,ROOT,read

def main():
    candidates=read(DEST/'abo_secondary_dev_reserve.json')['units']
    with np.load(AN/'abo2000_multiview_diagnosis/features.npz') as bank:
        categories=set(bank['dev_labels'])
    selected={v['representative']['spin']:v['representative'] for v in candidates if v['representative']['category'] in categories}
    manifest=read(DATA/'manifest.json')
    blocked={r['sha'] for r in manifest['rows']}|{r[2] for r in manifest['excluded']}
    rows=[]
    with (ROOT/'outputs/abo_prep/spin_records.jsonl').open() as file:
        for line in file:
            r=json.loads(line);s=r['spin_id']
            if s not in selected:continue
            assert r['split']=='val' and r['status']=='ok'
            passed={pair[k] for pair in r['pairs'] if pair['reason']=='measured' for k in ('a0','a1')}-set(ROI_AZIMUTHS)
            az=distant_four(sorted(passed))
            if not az:continue
            paths=[Path('/workspace/datasets/ABO/eligible/val')/s[:2]/s/f'{s}_{j:02}.jpg' for j in az]
            sha=[hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
            if set(sha)&blocked:continue
            rows.append(dict(**selected[s],views=az,sha=sha,square=r['square']))
    counts=Counter(z for r in rows for z in set(r['sha']))
    clean=[r for r in rows if all(counts[z]==1 for z in r['sha'])]
    (DEST/'abo_secondary_views.json').write_text(json.dumps(dict(role='separate development reserve, no scores',
        actual_four_view_objects=len(clean),categories=len({r['category'] for r in clean}),rows=clean)))
    print('secondary four-view QC',len(clean))
if __name__=='__main__':main()
