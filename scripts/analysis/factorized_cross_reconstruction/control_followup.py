"""Fixed midpoint and paired Control loss deletions on the recorded schedule."""
import argparse
import numpy as np
import torch
from torch.nn import functional as F

from fit import AN, OUT, MAIN, Factorized, digest, read, write, load_fit_bank, run_arms

DEST = AN / 'factorized_control_followup'
ABLATIONS = ('NoRotation','NoIdentity')
BASELINES = ('Frozen','Control')


class Midpoint(Factorized):
    def codes(self, x):
        frozen = F.normalize(x, dim=-1) @ self.rotation
        control = F.normalize(frozen+self.encoder(frozen),dim=-1)
        return .5*(frozen+control)


def lock_and_fit():
    DEST.mkdir(exist_ok=False)
    files = ['Control.pt','protocol.json','results.json','per_unit.json','schedule.npy',
             'catalog.npy','exposure.json','Control_history.json']
    hashes = {name:digest(OUT/name) for name in files}
    ck = torch.load(OUT/'Control.pt',map_location='cpu',weights_only=True)
    assert ck['protocol']==hashes['protocol.json'] and ck['schedule']==hashes['schedule.npy'] and ck['step']==1000
    write('protocol.json',dict(parent=hashes,
        arms=['Midpoint',*ABLATIONS],seed=0,steps=1000,budget_gpu_seconds=360,
        blend='Unit frozen CLS @ stored orthogonal Q and unit Control final code, equal weights then unit concat. No readout fit for alignment. Fixed original Control decoder for intervention diagnostic.',
        fit='Only the named loss is removed, same initialization, self reconstruction, saved pairs, optimizer and final checkpoint.',
        evaluation='Reuse parent development eligibility, score APIs, paired bootstrap draws, noninferiority and practical margins; both Frozen and full Control comparators. Midpoint is the primary intervention for joint utility; ablations are conditional effects full Control minus each deletion; no winner selection. Any ablation gates are descriptive.',
        sessions='CORe50 gallery s2; s4/s6 separately, equal session weights per object.'),DEST)
    bank,rows = load_fit_bank()
    schedule = np.load(OUT/'schedule.npy')
    assert schedule.shape==(1000,64,3)
    inds = np.unique(schedule[:,:,:2])
    assert len(inds)==37759 and all(rows[i]['role']=='fit' and rows[i]['source']=='spin' for i in inds)
    torch.manual_seed(0)
    assert torch.equal(Factorized().rotation,ck['model']['rotation'])
    run_arms(bank,schedule,DEST,ABLATIONS,hashes['schedule.npy'])


def archived_draws(name,archived,prior,context):
    from evaluate import bootstrap
    from formation_geometry import ci
    old = archived[name]
    v = {}
    for k in ('d5','d90','paired','jerk'):
        table = old['distances'] if k in ('d5','d90') else old['geometry']
        v[k] = bootstrap([table[f][k] for f in context['fam']])
    v['d5_over_d90'] = v['d5']/v['d90']
    v['pose'] = bootstrap(old['pose'])
    for k in ('mAP','recall_at_1'):
        v[k] = bootstrap([old['retrieval'][i][k] for i in sorted(old['retrieval'])])
    for k,hits in old['recognition'].items():
        v[k] = bootstrap(hits,context['classes'])
    v['action'] = bootstrap(old['action'],clips=context['clips'])
    for k in ('top1','onset'):
        vals = [old['catalog'][j][k] for j in sorted(old['catalog'])]
        assert all(not context['exposure'][j]['overlap'] for j in old['catalog'])
        v['all_'+k] = v['clean_'+k] = bootstrap(vals)
    for k,val in v.items():
        prev = prior['endpoints'][name][k]
        assert np.isclose(val[0],prev['point']) and np.allclose(ci(val)['ci95'],prev['ci95']), (name,k)
    return v


def score():
    from evaluate import score_models, assess
    from formation_geometry import ci
    from threadpoolctl import threadpool_limits

    lock = read(DEST/'protocol.json')
    assert all(digest(OUT/name)==sha for name,sha in lock['parent'].items())
    prior = read(OUT/'results.json')
    archived = read(OUT/'per_unit.json')
    models = {}
    for name in lock['arms']:
        midpoint = name=='Midpoint'
        m = Midpoint() if midpoint else Factorized()
        p = OUT/'Control.pt' if midpoint else DEST/(name+'.pt')
        ck = torch.load(p,map_location='cpu',weights_only=True)
        assert ck['step']==1000 and ck['schedule']==lock['parent']['schedule.npy']
        assert ck['protocol']==(lock['parent']['protocol.json'] if midpoint else digest(DEST/'protocol.json'))
        m.load_state_dict(ck['model'])
        models[name] = m.eval()
    # Rebuild matched bootstrap draws from archived unit outcomes (no baseline inference).
    with threadpool_limits(3):
        history,scale,raw,context = score_models(models)
        for name in BASELINES:
            v = archived_draws(name,archived,prior,context)
            history[name]=v
            scale[name]=prior['scale'][name]
        decisions = {name:assess(history,scale,name,BASELINES,context['exposure']) for name in models}
        attribution = {a:{k:ci(v-history[a][k]) for k,v in history['Control'].items()} for a in ABLATIONS}
    write('per_unit.json',raw,DEST)
    write('results.json',dict(endpoints={a:{k:ci(v) for k,v in vals.items()} for a,vals in history.items()},
          scale=scale,decisions=decisions,full_control_minus_deletion=attribution,
          counts=context['counts'],gpu_hours=read(DEST/'fit_time.json')['gpu_seconds']/3600,
          protocol_sha=digest(DEST/'protocol.json')),DEST)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=['fit','score'])
    stage = parser.parse_args().stage
    torch.set_num_threads(2 if stage=='fit' else 3)
    (lock_and_fit if stage=='fit' else score)()
