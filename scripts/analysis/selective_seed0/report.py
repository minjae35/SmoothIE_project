"""Write a Korean decision record from endpoint summaries and the pre-score lock."""
from surface import OUT,ROOT,json,np
from pathlib import Path

def read(p):return json.loads(p.read_text())
def duration(s):return f'{int(s//60)}분 {s%60:.1f}초'
def main():
    result=read(OUT/'results.json');m=result['metrics'];c=m['control'];l=m['local'];g=m['global']
    t=result['timing'];rt=result['training'];ca=read(OUT/'calibration.json');ex=OUT/'excluded_weight_decay'
    extra=read(ex/'reason.json')['stopped_at']-read(ex/'process_times.json')['control']['launch']
    provenance=read(OUT/'provenance.json')
    original_launch=read(ex/'process_times.json')['control']['launch']
    scores={k:read(OUT/k/'development.json') for k in m};real={k:read(OUT/k/'real_scores.json') for k in m}
    N=['frozen','control','local','global'];names={'frozen':'Frozen DINOv2','control':'Correspondence Control','local':'Local Smoothness','global':'Global Smoothness'}
    common=lambda s:'[{}]({})'.format(s,'../../outputs/smoothie_analysis/selective_seed0/'+s)
    lines=[];add=lines.append
    add('# Selective Smoothness · seed 0 본학습과 개발 평가')
    passed=sum(result['checks'].values())
    add(f"\n**확대 판정 {passed}/6 충족.** "+('기존 규약상 추가 seed로 진행할 근거가 있다.' if result['expand'] else '기존 규약에 따라 추가 seed와 독립 평가로 확대할 근거가 부족하다.')+' 세 학습군은 최종 10,000 update, Frozen은 0 update에서 같은 표현으로 비교했다. ALOI·NAVI의 모델 점수는 열지 않았다. '+common('results.json'))
    add('\n## 개발 결과\n')
    add('| 모델 | 5° 정렬 제곱거리 ↓ | 5° P95 ↓ | 대응 MRR ↑ | PCK@14 ↑ | 정답−최강 오답 cosine margin ↑ | ABO 범주 ↑ | ABO 시점 MAE ↓ | CORe50 mAP ↑ | R@1 ↑ |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for k in N:
        a=m[k];add(f"| {names[k]} | {a['d5']:.5f} | {a['p95']:.5f} | {a['mrr']:.5f} | {a['pck']:.2%} | {a['margin']:.4f} | {a['category']:.2%} | {a['mae']:.2f}° | {a['map']:.5f} | {a['r1']:.2%} |")
    add('\nObjaverse 개발 124개 중 표면 대응이 있는 111개에서 729,543개 정방향·역방향 관측을 사용했다. MRR은 수정된 같은 물체·다른 물체 negative 중 정답의 역순위이며 동률은 보수적으로 처리했다. PCK는 유효 전경 패치 중심을 전부 검색해 최고 cosine 위치가 정답에서 14px 이내인지 셌다. 두 지표는 2°, 5°, 10°, 30°를 포함한다. 물체·각도·비어 있지 않은 방향별 쌍·점 순으로 균등 평균했고, 5° P95는 같은 가중치의 경험적 분위수다. 입력 목록과 집계 단위를 개발 모델 점수 확인 전에 파일에 남겼다. '+common('dev_lock.json'))
    add('\nABO는 기존 1,093개 참조 제품군에서 만든 51개 범주 prototype과 62개 개발 제품군의 고정 4뷰를 사용했다. 점수는 개발 17범주 macro top-1이다. 시점은 별도 64제품군의 1,145개 고정 query에서 동일 물체 내 각도 MAE를 구했다. CORe50은 기존 15실물, 3세션, 13,491장의 같은 범주 cross-session mAP·R@1이다. RGB 336×336, 유효 패치별 정규화→평균→다시 정규화한 768차원 판독을 Frozen과 세 군에 공통 적용했다. [ABO 고정 원규약](../../outputs/smoothie_analysis/instance_aware/multiview_lock.json) · [CORe50 판독기](../../scripts/cache_anchor_motion.py)')
    add('\n## 사전 확대 기준\n')
    add('| 기준 | 관측값 | 판정 |\n|---|---:|---|')
    vals=[('Control의 MRR > Frozen',f"{c['mrr']-m['frozen']['mrr']:+.5f}"),('Local의 5° 평균 거리, Control보다 10% 이상 감소',f"{result['d5_relative_reduction']*100:.2f}% 감소"),('Local의 5° P95 악화 없음',f"{l['p95']-c['p95']:+.5f}"),('Local PCK 하락 ≤1%p',f"{100*(l['pck']-c['pck']):+.2f}%p"),('Local ABO 범주 하락 ≤1%p',f"{100*(l['category']-c['category']):+.2f}%p"),('Local CORe50 mAP 차이 >0',f"{l['map']-c['map']:+.5f}")]
    for (label,value),ok in zip(vals,result['checks'].values(),strict=True):add(f"| {label} | {value} | {'충족' if ok else '미충족'} |")
    add('\nLocal−Global은 사전에 정한 보조 비교다. 아래 95% 구간은 동일 물체를 짝지어 10,000회 재표집한 기술적 구간이다. ABO 범주는 범주 내 제품군을 재표집했다. 단일 seed의 구간은 학습 난수에 따른 불확실성을 포함하지 않는다. '+common('results.json'))
    add('\n| Local의 비교 대상 | 5° 평균 거리 차이 [95% 구간] | PCK 차이, %p | CORe50 mAP 차이 [95% 구간] | ABO 시점 MAE 차이 |\n|---|---:|---:|---:|---:|')
    for k in ('control','global'):
        v=result['contrasts']['local_minus_'+k]
        def value(key,scale=1):
            o=v[key];lo,hi=o['ci95'];return f"{o['difference']*scale:+.5f} [{lo*scale:+.5f}, {hi*scale:+.5f}]"
        add(f"| {names[k]} | {value('d2_5')} | {value('pck',100)} | {value('map')} | {value('mae')}° |")
    add(f"\n**해석.** Local은 Control보다 5° 평균 정렬거리를 {result['d5_relative_reduction']:.2%}, Global보다 {1-l['d5']/g['d5']:.2%} 줄였다. PCK도 두 군보다 높아, 이 seed의 합성 개발 물체에서 가시 표면에 적용한 항의 추가 효용이 관측됐다. CORe50에서 Local−Global은 {l['map']-g['map']:+.5f}였고, Local−Control은 {l['map']-c['map']:+.5f}로 물체별 구간에 0이 들어갔다. Frozen의 실물 검색 mAP는 {m['frozen']['map']:.5f}로 가장 높았다. Local은 Control보다 범주 판독이 {100*(c['category']-l['category']):.2f}%p 떨어져, 의미 정보 보존과 실물 검색 효용을 함께 확인한다는 연구 목적은 달성하지 못했다. 한 판독 과제의 하락만으로 표현 전체의 의미 정보가 소실됐다고 단정할 수 없다.")
    add('\n## 각도·색 단서·전체 표현 진단\n')
    add('| 모델 | 2° 평균 / P95 | 10° 평균 / P95 | 30° 평균 / P95 | 색만으로 맞는 점 MRR | 색만으로 못 맞히거나 동률인 점 MRR |\n|---|---:|---:|---:|---:|---:|')
    for k in N:
        a=scores[k];ss=a['synthetic'];angles=[f"{ss['all'][f'd2_{d}']:.4f} / {a['angle_p95'][str(d)]:.4f}" for d in (2,10,30)]
        add('| '+' | '.join([names[k],*angles,f"{ss['color_easy']['mrr']:.5f}",f"{ss['color_hard_tied']['mrr']:.5f}"])+' |')
    a=scores['control'];add(f"\n개발의 실제 후보에서 source 한 픽셀 RGB만으로 정답이 모든 negative보다 가까운 점은 **{a['color_easy']:,}/{a['color_easy']+a['color_hard_tied']:,} ({a['color_easy']/(a['color_easy']+a['color_hard_tied']):.1%})**다. 동률 또는 오답 {a['color_hard_tied']:,}개, negative가 없는 점 {a['no_negative']:,}개다. 두 층의 성적은 색 단서의 가용성에 따른 기술적 분석이다. 모델이 내부에서 색만 사용했는지는 이 비교로 식별할 수 없다. "+common('local/development.json'))
    add('\n| 모델 | 전역 D5 | 전역 D90 | 미세 turning (°) | log-speed 1차 / 2차 | 정의되지 않은 창 |\n|---|---:|---:|---:|---:|---:|')
    for k in N:
        a=real[k]['trajectory'];add(f"| {names[k]} | {a['global_d5']:.5f} | {a['global_d90']:.5f} | {a['turning_deg']:.3f} | {a['log_speed_first']:.4f} / {a['log_speed_second']:.4f} | {a['undefined']}/{a['windows']} |")
    add('\n전역 지표는 기존 ABO 64제품군과 고정 1,199개 창을 사용한 설명 지표다. 확대 판정에는 사용하지 않았다.')
    add('\n## 학습·평가 실제 경과시간\n')
    add('| 학습군 | 첫 100 update | 학습 루프 시작→최종 체크포인트 | clip 적용 횟수 / 10,000 | 101–10,000 속도 (update/s) | 학습 GPU 이용률¹ |\n|---|---:|---:|---:|---:|---:|')
    for k in N[1:]:
        a=rt[k];add(f"| {names[k]} | {a['first100_s']:.2f}초 | {duration(a['optimizer_wall_s'])} | {a['clips']:,} | {a['after_100_updates_per_s']:.2f} | {a['sampled_mean_gpu']:.1f}% |")
    add(f"\n¹ 각 군의 실제 학습 구간에서 해당 GPU를 10초 간격으로 관측한 평균이다. 첫 정상 학습 루프 시작→마지막 체크포인트 **{duration(t['train_span_s'])}**. 개발 평가 그룹의 첫 시작→마지막 모델 채점 완료 **{duration(t['eval_span_s'])}**, 두 그룹 중 하나라도 채점한 시간 합집합 **{duration(t['eval_active_union_s'])}**. 학습과 평가가 겹친 시간 **{duration(t['eval_train_overlap_s'])}**. 정상 학습 시작→마지막 모델 채점은 **{duration(t['through_model_scoring_s'])}**다. 최종 집계까지는 **{duration(provenance['aggregation_end']-t['initial_update_loop'])}**이며, 최초 잘못된 실행 시작부터 최종 집계까지는 **{duration(provenance['aggregation_end']-original_launch)}**다. 학습 시간은 optimizer를 준비한 뒤 첫 배치 대기부터 최종 저장까지 잰 벽시계 시간이다. ")
    for a in t['eval_groups']:
        add(f"\n- {'·'.join(names[k] for k in a['names'])} 개발 평가 {duration(a['end']-a['begin'])}. 합성 {duration(a['synthetic_s'])}, 실물 {duration(a['real_s'])}.")
    gpu=result['sampled_gpu'];add(f"\n정상 실행 구간 10초 주기 nvidia-smi 표본의 GPU 0/1 평균 사용률은 {gpu['0']['mean_util']:.1f}% / {gpu['1']['mean_util']:.1f}%, 표본 최대 VRAM은 {gpu['0']['peak_mib']:,} / {gpu['1']['peak_mib']:,} MiB다. 대기 시간도 포함한 평균이다. "+common('resource_samples.csv'))
    add(f"\n**제외한 실행.** 최초 Control·Local에 AdamW weight decay 0.01이 적용된 오류를 발견해 각 군의 마지막 100-step 로그가 6,900일 때 중단했다. 두 군이 함께 점유한 경과시간은 약 {duration(extra)}다. 이 체크포인트는 개발 평가에 사용하지 않았다. 올바른 1e−4로 두 군을 동일 초기화부터 다시 시작했고, Global은 첫 실행부터 올바른 값을 썼다. 세 최종 체크포인트의 optimizer 값도 직접 대조했다. "+common('excluded_weight_decay/reason.json'))
    b=read(OUT/'production_batch.json')
    add(f"\n실제 첫 배치에서 RGB와 {b['positive_queries']}개 positive는 종전과 같고 {b['changed_negative_rows']}개 query의 negative가 바뀌었다. 세 군 모두 같은 seed 0의 고정 일정·물체별 가중·학습 전용 32개 배치 해시와 초기 가중치 해시를 확인했다. 한 번 산출한 λ는 Local {ca['local']:.6f}, Global {ca['global_coefficient']:.6f}였다. 마지막 4블록 Q/V LoRA(rank=alpha=4), 학습 가능 49,152개, AdamW lr 1e−5, weight decay 1e−4, clip 1, bf16, update당 4물체×3뷰를 사용했다. "+common('production_batch.json')+' · '+common('calibration.json'))
    add('\n체크포인트와 재현 자료는 /workspace에 보존했다. '+ ' · '.join(common(k+'/checkpoint.pt') for k in N[1:])+' · '+common('provenance.json')+' · '+common('results.json'))
    (ROOT/'docs/plans/2026-11-27_selective_seed0_results_KO.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
