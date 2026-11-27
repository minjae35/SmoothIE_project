"""Build the reviewed cohort and reuse the prior verified feature banks."""
import sys
import shutil
import yaml
import smooth_representation_data as data
import smooth_representation_schedule as schedule
from audit_smooth_representation_exclusions import DEST,write

PILOT=data.OUT
DATA=DEST/'data'

def main():
    DATA.mkdir(exist_ok=True)
    data.OUT=schedule.OUT=DATA
    lock=DATA/'config.lock.yaml'
    if not lock.exists():shutil.copyfile(PILOT/'config.lock.yaml',lock)
    cfg=yaml.safe_load(lock.read_text())
    stage=sys.argv[1]
    if stage=='prepare':
        review=data.read(DEST/'reviewed_links.json')
        data.prepare(cfg,set(review['cut']))
        m=data.read(DATA/'manifest.json')
        old=data.read(PILOT/'manifest.json')
        excluded={s for s,a,h,r in m['excluded']}
        assert {s for s,a,h,r in old['excluded']}-excluded==set(review['recovered'])
        assert not {r.get('image_id') for r in m['rows']}&set(review['cut'])
        for k in ('sha','family','group'):
            a,b=[{r[k] for r in m['rows'] if r['role']==role} for role in ('fit','monitor')]
            assert not a&b
        write('training_cohort.json',dict(restart=True,prior_manifest=data.sha256(PILOT/'manifest.json'),
              manifest=data.sha256(DATA/'manifest.json'),review=data.sha256(DEST/'reviewed_links.json'),summary=m['summary']))
        schedule.lock()
    elif stage=='cache':
        data.cache(cfg,int(sys.argv[2]),2,PILOT)
if __name__=='__main__':main()
