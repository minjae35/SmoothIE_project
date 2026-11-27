from common import *

def main():
    fit=read(OUT/'fit_report.json')
    geometry=read(OUT/'geometry.json')
    mv=read(OUT/'multiview.json')
    core=read(OUT/'retrieval.json')
    m=core['mAP']
    r=core['recall_at_1']
    screens={
        'both_fit_feasible':all(v['final']['feasible'] for v in fit.values()),
        'existing_geometry_gate':geometry['gate']['passed'],
        'map_noninferior_prior_proposed':m['contrasts']['candidate_minus_proposed']['lower95_one_sided']>-.002,
        'recall_noninferior_prior_proposed':r['contrasts']['candidate_minus_proposed']['lower95_one_sided']>-.005,
        'frozen_retrieval_screen':all(core[k]['means']['candidate']>=core['frozen_reference'][k]-.03 for k in ('mAP','recall_at_1'))
    }
    margins={}
    for name in ('control','raw_control','proposed'):
        key='candidate_minus_'+name
        for dataset,metric,minimum in [('ABO',mv,.01),('CORe50',m,.005)]:
            v=metric['contrasts'][key]
            screens[dataset+'_'+key]=v['point']>minimum
            margins[dataset+'_'+key]=v['ci95'][0]>minimum
    result={'protocol_sha256':sha256(OUT/'protocol.txt'),'checkpoint_sha256':{s:sha256(OUT/f'{s}_map.npz') for s in ROLES},
            'checks':screens,'development_success':all(screens.values()),'ci95_lower_above_margin':margins,
            'geometry_checks':geometry['gate']['checks'],
            'nearest_family_is_exploratory':True,'official_test_used':False,
            'old_32_eligible_for_independent_confirmation':False}
    write(OUT/'decision.json',result)
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
