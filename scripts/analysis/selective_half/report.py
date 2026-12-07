import csv
from diagnostic import *
DOC=ROOT/'docs/plans/2026-11-27_selective_half_KO.md'
CORE=['syn_d5','syn_p95','nav_aligned','nav_pck','nav_rotation_failure_penalized','category','view_mae','pool_map','patch_map','JF']
PNL=[('Objaverse의 표면 대응',['syn_d5','syn_p95','syn_mrr','syn_pck','syn_margin']),
     ('NAVI의 표면 대응과 상대 자세',['nav_aligned','nav_p95','nav_pck','nav_mrr','nav_margin','nav_rotation_failure_penalized','nav_acc10']),
     ('ABO pooled 특징의 궤적',['global_d5','global_d90','turning_deg','coarse_deg','log_speed_first','log_speed_second']),
     ('ABO 범주·시점, CORe50 검색, DAVIS 분할',['category','view_mae','pool_map','pool_r1','patch_map','patch_r1','J','F','JF'])]
LABEL={'syn_d5':'5° 거리 ↓','syn_p95':'5° P95 ↓','syn_pck':'합성 PCK (%) ↑','syn_mrr':'합성 MRR ↑','syn_margin':'합성 margin ↑','nav_aligned':'NAVI 거리 ↓','nav_p95':'거리 P95 ↓','nav_pck':'NAVI PCK (%) ↑','nav_mrr':'MRR ↑','nav_margin':'margin ↑','nav_rotation_failure_penalized':'PnP 회전 (°) ↓','nav_acc10':'회전 ≤10° (%) ↑','global_d5':'전역 D5','global_d90':'전역 D90','turning_deg':'미세 회전각 (°) ↓','coarse_deg':'거친 회전각 (°)','log_speed_first':'log-speed 1차','log_speed_second':'log-speed 2차','category':'범주 (%) ↑','view_mae':'시점 MAE (°) ↓','pool_map':'pool mAP ↑','patch_map':'patch mAP ↑','pool_r1':'pool R@1 (%) ↑','patch_r1':'patch R@1 (%) ↑','J':'J ↑','F':'F ↑','JF':'J&F ↑'}
PERCENT={'syn_pck','nav_pck','nav_acc10','category','pool_r1','patch_r1','J','F','JF'}
def fmt(k,v,sign=False):
    n=2 if k in PERCENT or k in ('turning_deg','coarse_deg','nav_rotation_failure_penalized','view_mae') else 5
    return format(v*(100 if k in PERCENT else 1),('+' if sign else '')+'.'+str(n)+'f')
def main():
    r=read(OUT/'results.json');ab=r['by_endpoint'];avg=r['mean_sd'];cmp=r['comparisons']
    # The CSVs keep native [0,1] units for proportions and raw units for angles and distances.
    with (OUT/'seed_scores.csv').open('w') as f:
        w=csv.writer(f);cols=list(ab['full_frozen']);w.writerow(['condition_model_seed',*cols])
        for n,row in ab.items():w.writerow([n,*[row[k] for k in cols]])
    with (OUT/'paired_ci.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['contrast','seed','metric','difference','lower95','upper95','seed_sd'])
        for tag,d in cmp.items():
            for k,v in d.items():
                for s,a in v.items():w.writerow([tag,s,k,a['point'],*a['ci95'],a.get('seed_sd','')])
    R='../../outputs/smoothie_analysis/selective_half'
    lines=['# Selective Smoothness · LoRA 업데이트 50% 개발 진단','',
      f'Frozen DINOv2와 10,000-update 학습 모델 9개를 기준으로, 같은 9개 업데이트를 절반으로 줄인 조건을 비교했다. 기존 seed 0 판정은 5/6이며 ALOI는 미개봉이다. [사전 규약·가중치 해시]({R}/protocol.json) · [전체 결과]({R}/results.json) · [각 seed의 31개 지표]({R}/seed_scores.csv) · [모든 대비와 신뢰구간]({R}/paired_ci.csv)','']
    note=OUT/'interpretation_KO.txt'
    if note.exists():lines.extend([note.read_text().strip(),''])
    lines+=['## 선례와 구현','',
        '과거 WiSE-FT는 기존 Proposed와 second-order 학생의 250-step 체크포인트 사이를 α=0.1, 0.25, 0.5로 보간했다. ABO 1,199개 창을 사용했고 통과한 계수는 0개였다. Frozen+B 1:1은 이미지별 최종 특징을 결합했다. 별도의 task vector는 Proposed에 100-step Candidate−Control을 계수 1로 더했다. 이번 Selective Smoothness 원본은 10,000-step Q/V LoRA 세 군×세 seed이며 해시가 별도로 고정돼 있다. 해당 체크포인트의 50% 진단 선례는 찾지 못했다. [기존 WiSE-FT 코드](../../scripts/experiments/target_distill/eval_wise_ft.py) · [당시 결과](../../outputs/smoothie_analysis/second_order/wise_ft.json) · [특징 결합](../reports/frozen_b_midpoint.md) · [task vector](../../outputs/smoothie_analysis/instance_aware/task_vector_exploratory.json)','',
        'WiSE-FT의 가중치 보간을 Frozen DINOv2의 고정 backbone과 LoRA 곱에 적용했다. $W_{0.5}=W_0+0.5(\\alpha/r)BA$. 순전파에 쓰이는 기존 Q/V 모듈과 A는 그대로 두고, 별도의 평가용 사본에서 B만 0.5배 했다. rank=α=4다. 원본·사본의 4블록×Q/V×9개 체크포인트에서 float64로 곱을 대조했다. 72개 모두 최대 절대오차가 0이었으며 추론 활성값의 비례 관계는 가정하지 않았다. 원래 파일들의 해시도 확인했다. [WiSE-FT 논문](https://arxiv.org/abs/2109.01903) · [어댑터 구현](../../src/smoothie/models/lora_student.py) · [사본 생성과 검사](../../scripts/analysis/selective_half/diagnostic.py)','',
        '## 평가 모집단과 통계','',
        'Objaverse dev 124물체 중 대응이 있는 111개, 기존 729,543개 대응 관측을 사용했다. 5° 정렬 거리와 물체·방향 균등 가중 경험적 P95를 구했다. NAVI는 고중첩 실사 31물체·470쌍, 940방향·92,825개 대응의 기존 crop을 사용했다. Pose는 공통 가시 source의 3D점과 검색된 target 좌표의 상대 회전 오차이며 실패에 180°를 부여한다. ABO 범주는 62제품군·17범주 macro top-1, 시점은 64제품군·1,145 query, 궤적은 기존 1,199개 창과 제품군 가중치다. CORe50은 15실물·13,491프레임의 고정 pooled/patch 검색이다. DAVIS는 30시퀀스·61물체의 최종 J, F와 J&F다. [원 개발 규약](../../outputs/smoothie_analysis/selective_seed0/dev_lock.json) · [NAVI 및 CORe50 재현](2026-11-27_selective_seed_replication_KO.md) · [DAVIS](2026-11-27_selective_davis_KO.md)','',
        '같은 모델의 0.5−1, 각 조건의 Frozen 대비, 같은 스케일에서 Local−Control/Global과 스케일에 따른 이 격차의 변화를 계산했다. 95% 구간은 물체·제품군 또는 시퀀스 단위 paired bootstrap 10,000회다. ABO 범주는 범주 안에서 재표집하고 범주를 동일 가중했다. DAVIS는 같은 시퀀스를 뽑아 그 안의 모든 물체를 유지한 후 물체를 동일 가중했다. P95도 뽑힌 물체의 원래 점 가중치로 다시 계산했다. 세 seed 평균 구간은 같은 추출 인덱스로 얻은 각 seed의 대비를 평균한다. SD는 seed 간 표본 표준편차이며 새 학습 seed에 대한 신뢰구간과 구분한다. NAVI 3개 주 지표에는 원래의 29개 촬영 연결 성분 구간과 여섯 대비 Holm 보정도 보존했다. 다른 과제의 구간은 기술적 비교다. '+f'[NAVI 추가 통계]({R}/navi/paired_sensitivity.json)','']
    def header(cols):
        lines.append('| '+' | '.join(cols)+' |');lines.append('|'+'|'.join(['---']+['---:']*(len(cols)-1))+'|')
    for title,cols in PNL:
        lines.extend(['## '+title,'','세 seed 평균 ± 표본 SD. 비율과 DAVIS 점수는 0–100, mAP·MRR은 0–1이다.',''])
        header(['조건']+[LABEL[k] for k in cols])
        lines.append('| '+' | '.join(['Frozen']+[fmt(k,ab['full_frozen'][k]) for k in cols])+' |')
        for arm in ARMS:
            for lev,scale in [('full','1.0'),('half','0.5')]:
                d=avg[lev+'_'+arm];lines.append('| '+' | '.join([arm+' '+scale]+[fmt(k,d[k]['mean'])+' ± '+fmt(k,d[k]['sd']) for k in cols])+' |')
        lines.append('')
    for title,tag in [('0.5 Local과 각 기준의 짝지은 차이','half_local_minus_')]:
        lines+=['## '+title,'','아래 비율의 차이는 %p, DAVIS 차이는 점이다.','']
        header(['지표','Local−Control [95%]','Local−Global [95%]','Local−Frozen [95%]','Local 0.5−1.0 [95%]'])
        for k in CORE+['global_d5','turning_deg','coarse_deg','log_speed_first','log_speed_second','J','F']:
            v=[cmp[t][k]['average'] for t in [tag+'control',tag+'global',tag+'frozen','half_minus_full_local']]
            lines.append('| '+' | '.join([LABEL[k]]+[fmt(k,x['point'],True)+' ['+', '.join(fmt(k,n,True) for n in x['ci95'])+']' for x in v])+' |')
    lines+=['','## Seed별 50% 결과','']
    header(['모델·seed']+[LABEL[k] for k in CORE])
    for s in range(3):
        for a in ARMS:
            v=ab[f'half_{a}_{s}'];lines.append('| '+' | '.join([f'{a} · {s}']+[fmt(k,v[k]) for k in CORE])+' |')
    lines+=['','## 실행 시간과 재사용','',
        f"두 RTX 4090에서 첫 모델 평가 시작부터 마지막 채점까지 {r['evaluation_wall_s']:.1f}초, paired 집계 저장까지 {r['start_to_statistics_s']:.1f}초였다. 통계 계산 자체는 {r['statistic_compute_s']:.1f}초다. 아래는 GPU별 실제 작업 구간(초)으로 두 열은 병렬이다.",'']
    header(['과제','GPU 0','GPU 1'])
    for k,l in [('real','ABO·CORe50 pooling'),('syn','Objaverse와 누락된 원본 기준'),('navi','NAVI 매칭·PnP'),('davis','DAVIS 마스크 예측'),('patch','CORe50 패치 검색')]:
        a,b=r['per_worker_stage_seconds'][k];lines.append(f'| {l} | {a:.1f} | {b:.1f} |')
    lines+=['','기존 Frozen·원본의 NAVI/ABO 판독/검색/DAVIS와 seed 0의 합성 평가를 재사용했다. seed 1·2 원본의 누락된 합성 평가만 저장 렌더에서 보충했고, 원본 궤적은 저장 pooled 특징에서 복원했다. 50% 조건은 평가 전용 체크포인트로 직접 추론했다. 공통 DINO 첫 8블록과 준비된 RGB를 공유했으며 학습·데이터 다운로드·렌더링은 0회다. '+f'[모델·시퀀스별 DAVIS 점수]({R}/davis/scores) · [NAVI 원자료]({R}/navi) · [검색 원자료]({R}/patch)']
    DOC.write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
