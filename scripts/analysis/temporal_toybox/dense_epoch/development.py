"""Score the fixed 72 opened query objects in both cross-clip directions."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from data import DEV, ROOT
sys.path.insert(0,str(ROOT/'src'))
from smoothie.models.smoothie import normalize_uint8
from smoothie.metrics.trajectory import window_scores, log_speed_jerk
from smoothie.metrics.retrieval import retrieval_scores_tie_aware


class Development:
    @torch.no_grad()
    def __init__(self,model):
        self.rows=[r for r in json.loads((DEV/'manifest.json').read_text())['rows'] if r['role']=='query']
        assert len(self.rows)==72
        names=sorted({n for r in self.rows for k in ('rxplus','ryplus','series') for n in r[k]})
        self.lookup={n:i for i,n in enumerate(names)}
        self.prefix=[]
        for i in range(0,len(names),32):
            pixels=[]
            for n in names[i:i+32]:
                with Image.open(DEV/'png'/Path(n).name) as im:
                    pixels.append(np.asarray(im.convert('RGB').resize((336,336),Image.Resampling.BILINEAR)))
            rgb=torch.from_numpy(np.stack(pixels)).cuda().permute(0,3,1,2)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                x=model.backbone.prepare_tokens_with_masks(normalize_uint8(rgb,'cuda'))
                for block in model.backbone.blocks[:8]:
                    x=block(x)
            self.prefix.append(x.cpu())

    @torch.no_grad()
    def score(self,model):
        encoded=[]
        for tokens in self.prefix:
            with torch.autocast('cuda',dtype=torch.bfloat16):
                x=tokens.cuda()
                for block in model.backbone.blocks[8:]:
                    x=block(x)
                patches=model.backbone.norm(x)[:,1:].float()
            encoded.append(F.normalize(F.normalize(patches,dim=-1).sum(1),dim=-1).cpu().numpy())
        bank=np.concatenate(encoded)
        def features(names):
            return bank[[self.lookup[n] for n in names]]
        result=[]
        for row in self.rows:
            peers=[r for r in self.rows if r['category']==row['category']]
            score=dict(category=row['category'],id=row['id'])
            maps,margins=[],[]
            for query,gallery in [('ryplus','rxplus'),('rxplus','ryplus')]:
                q=features(row[query])
                g=features([n for p in peers for n in p[gallery]])
                ids=np.asarray([p['id'] for p in peers for _ in p[gallery]])
                ret=retrieval_scores_tie_aware(q,[row['id']]*len(q),g,ids)
                sim=q@g.T
                margins.extend(sim[:,ids==row['id']].max(1)-sim[:,ids!=row['id']].max(1))
                maps.append(ret['mAP'])
            seq=features(row['series'])
            angles,jerks=[],[]
            for i in range(3):
                w=window_scores(seq[i:i+5])
                j=log_speed_jerk(seq[i:i+5])
                if w is None or j is None:
                    raise RuntimeError('degenerate dev window')
                angles.append(w['alpha_h'])
                jerks.append(j)
            score.update(map=float(np.mean(maps)),legacy_map=maps[0],reverse_map=maps[1],
                         distance=float((1-(seq[1:]*seq[:-1]).sum(1)).mean()),margin=float(np.mean(margins)),
                         jerk=float(np.mean(jerks)),angle=float(np.mean(angles)))
            result.append(score)
        return dict(objects=result,mean={k:float(np.mean([r[k] for r in result])) for k in result[0] if k not in ('category','id')})
