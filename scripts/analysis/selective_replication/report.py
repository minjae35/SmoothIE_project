from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'outputs/smoothie_analysis/selective_replication'
DOC=ROOT/'docs/plans/2026-11-27_selective_seed_replication_KO.md'
R='../../outputs/smoothie_analysis/selective_replication'
ARMS=['control','local','global']
NAMES=dict(control='Control',local='Local',frozen='Frozen DINOv2')
NAMES['global']='Global'
# label, multiplier, decimal places
COL={
'aligned':('동일 표면 거리 ↓',1,5),'p95':('거리 P95 ↓',1,5),'pck':('PCK@14 (%) ↑',100,2),
'mrr':('대응 MRR ↑',1,5),'margin':('cosine margin ↑',1,5),'endpoint_px':('픽셀 오차 ↓',1,2),
'rotation_failure_penalized':('평균 회전 오차 (°) ↓',1,2),'acc5':('회전 ≤5° (%) ↑',100,2),
'acc10':('회전 ≤10° (%) ↑',100,2),'failed_directions':('PnP 실패 수 ↓',1,1),
'category':('범주 정확도 (%) ↑',100,2),'view_mae':('시점 MAE (°) ↓',1,2),
'pool_map':('평균 pooling mAP ↑',1,5),'patch_map':('패치 매칭 mAP ↑',1,5),
'pool_r1':('평균 pooling R@1 (%) ↑',100,2),'patch_r1':('패치 매칭 R@1 (%) ↑',100,2),
'gain_map':('패치−pool mAP',1,5),'gain_r1':('패치−pool R@1 (%p)',100,2)}
def fmt(k,x,signed=False):
    _,scale,precision=COL[k]
    return format(x*scale,('+' if signed else '')+'.'+str(precision)+'f')
def duration(s):
    m=int(s)//60
    return f'{m}분 {s-60*m:.1f}초'
def main():
    result=json.loads((OUT/'results.json').read_text());by=result['by_seed'];mean=result['mean_sd']
    three=result['paired_three_seed_mean'];timing=result['timing']
    lines=[]
    def add(x=''):
        lines.append(x)
    add('# Selective Smoothness 재현 실험 · seed 0, 1, 2');add()
    add('Seed 1·2를 각각 세 군에서 10,000 update까지 학습했다. Seed 0 및 Frozen DINOv2는 보존된 점수를 사용했다. Frozen은 단일 고정 참조다. 원래 5/6 판정은 유지하며 ALOI는 미개봉이다. '+f'[실행 규약]({R}/protocol.json) · [전체 결과·시간·체크포인트 해시]({R}/results.json)')
    add();add('## 연구 판단');add()
    add('Local의 NAVI 동일 표면 특징 거리는 seed 0·1·2에서 Control보다 각각 12.09%, 12.15%, 12.02% 작았고, Global보다 10.68%, 11.12%, 10.54% 작았다. 세 seed 평균 PCK는 75.60%였다. Control보다 +1.07%p [0.88, 1.27], Global보다 +1.09%p [0.92, 1.26] 높았다. 각 대조군과의 동일 표면 거리·PCK 비교는 세 seed 각각 Holm 보정 p<0.001이었다. 평균 순위는 개선됐지만 정답과 최강 오답의 cosine margin은 양쪽 대비 약 0.00124 감소했다.')
    add()
    add('CORe50 mAP는 두 판독에서 세 번 모두 Local이 앞섰다. Global 대비 세 seed 평균 차이는 pooling +0.00596, 패치 +0.00510이며 두 물체별 구간 모두 양수다. Control 대비 차이는 +0.00296, +0.00372이며 두 구간 모두 0을 포함한다. 패치 매칭이 Local과 Control의 격차를 키운 정도도 +0.00077 [−0.00156, +0.00302]였다. 검색의 추가 효용은 Global과 비교할 때 가장 분명하다.')
    add()
    add('ABO 범주의 Control 대비 차이는 −3.31, −0.37, 0.00%p였다. seed 0 수준의 하락은 새 두 seed에서 재현되지 않았다. Frozen 기준 88.46%와 비교하면 Local의 세 seed 평균 82.45%는 낮다. ABO 시점 MAE와 NAVI 상대 회전 오차는 학습 대조군과의 물체별 구간에 0이 들어간다. 후속 연구의 근거는 중첩이 큰 실제 표면의 안정화와 국소 대응에 집중된다. 이전에 채점한 같은 물체를 사용했으므로 새 물체 집합으로의 전이는 별도로 검증할 대상이다.')
    add();add('## 학습 조건과 평가 모집단');add()
    add('각 seed에서 초기 LoRA, 10,000개 배치 일정과 negative 표집을 세 군이 공유했다. 다른 seed 사이에는 기존 seed별 일정과 난수 초기화를 사용했다. 1,024개 Objaverse 학습 물체, update당 4물체×3뷰, 마지막 4블록 rank 4 Q/V LoRA, AdamW (lr 1e−5, weight decay 1e−4), clip 1, bf16을 유지했다. Local·Global 계수는 seed 0에서 고정한 0.300448·0.618041을 사용했다. '+f'[seed 1 배치·초기화]({R}/seed1/training_inputs.json) · [seed 2 배치·초기화]({R}/seed2/training_inputs.json)')
    add()
    add('NAVI는 기존 실사 31물체, 470쌍, 양방향 940회, 92,825개 대응점이다. 336px 물체 중심 crop과 타깃 유효 전경 패치를 사용했다. 모든 쌍은 중첩 2/3 이상이다. 상대 자세는 양쪽에서 보이는 source 점의 깊이와 모델이 찾은 target 좌표로 푼 PnP의 회전 오차다. 실패는 180°로 계산한다. ABO 범주는 17개 평가 범주·62개 제품군의 macro top-1, 시점은 64개 제품군·1,145개 query의 MAE다. CORe50은 15실물에서 세션 4·6 query 8,996장을 세션 2의 동일 범주 gallery와 비교했다. 패치 판독은 모델당 13,479,007쌍의 대칭 Chamfer다. [NAVI 원규약](../../outputs/smoothie_analysis/navi_external_seed0/protocol.json) · [ABO·CORe50 분할](../../outputs/smoothie_analysis/selective_seed0/dev_lock.json) · [패치 검색 원규약](../../outputs/smoothie_analysis/core50_patch_retrieval/protocol.json)')
    panels=[
        ('NAVI 동일 표면과 대응',['aligned','p95','pck','mrr','margin','endpoint_px']),
        ('NAVI 상대 자세',['rotation_failure_penalized','acc5','acc10','failed_directions']),
        ('ABO와 CORe50',['category','view_mae','pool_map','patch_map','pool_r1','patch_r1'])]
    def header(cols):
        add('| '+' | '.join(cols)+' |')
        add('|'+'|'.join(['---']+['---:']*(len(cols)-1))+'|')
    for name,cols in panels:
        add();add('## '+name);add()
        header(['seed','모델']+[COL[k][0] for k in cols])
        for seed in ('0','1','2'):
            for a in ARMS:
                add('| '+' | '.join([seed,NAMES[a]]+[fmt(k,by[seed][a][k]) for k in cols])+' |')
        for a in ARMS:
            add('| '+' | '.join(['평균 ± 표본 SD',NAMES[a]]+[fmt(k,mean[a][k]['mean'])+' ± '+fmt(k,mean[a][k]['sample_sd']) for k in cols])+' |')
        add('| '+' | '.join(['고정 참조',NAMES['frozen']]+[fmt(k,by['0']['frozen'][k]) for k in cols])+' |')
    add();add('## 같은 물체에서 Local과 대조군의 차이');add()
    add('차이는 Local에서 비교 모델을 뺀 값이다. 백분율 지표의 차이는 %p다. 각 seed 열과 3-seed 평균 열은 물체 단위 paired bootstrap 10,000회의 95% 구간을 포함한다. 세 seed 평균은 동일 물체의 차이를 먼저 평균했다. ABO 범주는 같은 범주 안에서 제품군을 재표집하고 범주별 동일 가중치를 유지했다. SD는 세 학습 seed의 점 추정치에 대한 표본 표준편차이며, 물체 bootstrap 구간은 새 학습 seed 변동을 포함하지 않는다.')
    add()
    header(['대조군','지표','seed 0 [95% 구간]','seed 1 [95% 구간]','seed 2 [95% 구간]','평균 [95% 구간]','차이 SD','평균차 +/−/동률 물체 수'])
    def interval(k,d):
        return fmt(k,d['difference'],True)+' ['+', '.join(fmt(k,v,True) for v in d['ci95'])+']'
    for ref in ('control','global'):
        for k in ('aligned','pck','margin','rotation_failure_penalized','category','view_mae','pool_map','patch_map','pool_r1','patch_r1','gain_map'):
            d=three[ref][k]
            vals=[interval(k,result['paired_by_seed'][s][ref][k]) for s in ('0','1','2')]
            add('| '+' | '.join([NAMES[ref],COL[k][0],*vals,interval(k,d),fmt(k,d['seed_difference_sd']),f"{d['positive']}/{d['negative']}/{d['tied']}"])+' |')
    add()
    add('NAVI의 31물체 paired 비교에는 원규약대로 촬영 연결 성분 29개를 재표집한 구간도 계산했다. 각 seed와 세 seed 평균에 대해 Local 대 두 학습 대조군의 거리·PCK·회전 오차 6개 양측 부호 무작위화 검정에 Holm 보정을 적용했다. 점 거리의 P95는 각 실행에서 점 단위 가중 분위수로 계산했다. 물체별 P95의 평균은 별도 보조 통계다. '+f'[보정 p값·촬영 단위 구간·Frozen 대비]({R}/results.json)')
    add();add('## 실제 경과시간');add()
    header(['seed / GPU','Control 학습','Local 학습','Global 학습','ABO·CORe50 pooling 평가','NAVI 평가·물체 집계','CORe50 패치 평가'])
    for seed,gpu in [('1',0),('2',1)]:
        x=timing['by_seed_s'][seed]
        add('| '+' | '.join([f'{seed} / GPU {gpu}']+[duration(x['train'][k]) for k in ARMS]+[duration(x['eval'][k]) for k in ('real','navi','patch')])+' |')
    add()
    add('두 RTX 4090을 병렬 사용했다. 첫 학습 루프 시작부터 마지막 학습 체크포인트까지 '+duration(timing['train_span_s'])+', 첫 평가 시작부터 최종 평가 종료까지 '+duration(timing['evaluation_span_s'])+'다. 두 단계의 실제 작업이 겹친 시간은 '+duration(timing['actual_train_eval_overlap_s'])+', 첫 학습부터 마지막 모델 평가까지 '+duration(timing['end_to_end_scoring_s'])+'다. 물체별 세 seed 비교 집계에 '+duration(timing['paired_aggregation_s'])+'가 추가됐다. 각 군의 학습 시간은 첫 배치 대기부터 최종 체크포인트 작성까지다.')
    add();add('## 원자료');add()
    for s in (1,2):
        add(f'- Seed {s} · [체크포인트·로그·물체별 ABO/CORe50]({R}/seed{s}) · [NAVI 방향·대응점·물체별 결과]({R}/seed{s}/navi) · [CORe50 패치 query·물체·세션별 결과]({R}/seed{s}/patch)')
    DOC.write_text('\n'.join(lines)+'\n')
if __name__=='__main__':
    main()
