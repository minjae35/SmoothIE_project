from lock import ROOT,OUT,NAMES,read
def ci(r):return f"{r['mean']:+.5f} [{r['ci95'][0]:+.5f}, {r['ci95'][1]:+.5f}]"
def main():
    s=read(OUT/'summary.json');models=s['models'];contrast=s['local_contrasts'];protocol=read(OUT/'protocol.json')
    name=dict(zip(NAMES,['Frozen DINOv2','Correspondence Control','Local Smoothness','Global Smoothness']))
    lines=['# CORe50에서 패치 직접 매칭과 평균 pooling 비교','',
        'seed 0에서 평가한 네 모델과 같은 15실물·13,491프레임을 사용했다. 세션 4·6의 query 8,996장 각각을 세션 2의 같은 범주 gallery 전체와 비교했다. Gallery는 세 범주를 합쳐 4,495장이다. 모델당 13,479,007쌍, 네 모델 합계 53,916,028쌍을 채점했다. [고정 규칙과 체크포인트 해시](../../outputs/smoothie_analysis/core50_patch_retrieval/protocol.json)','',
        'ViSiL의 프레임 간 지역 특징 매칭 원리를 참고해 대칭 Chamfer 유사도 하나를 고정했다. 기존 336×336 RGB에서 얻은 각 이미지의 유효 패치 576개를 개별 L2 정규화한다. 각 query 패치가 gallery에서 얻은 최고 cosine을 평균하고, 반대 방향의 평균과 1:1로 합친다. 네 모델 모두 576×576 전체를 검색했다. 별도 학습, 공간 위치 제약, foreground 선별, 후보 필터, pooled 점수와의 혼합은 적용하지 않았다. [ViSiL, ICCV 2019](https://openaccess.thecvf.com/content_ICCV_2019/html/Kordopatis-Zilos_ViSiL_Fine-Grained_Spatio-Temporal_Video_Similarity_Learning_ICCV_2019_paper.html) · [매칭 구현](../../scripts/analysis/core50_patch_retrieval/matcher.py)','',
        'AP는 기존 1e−5 점수 버킷 내 오답 우선 규칙을 따르고, R@1은 최고점 동률 전체가 정답일 때만 성공이다. Query를 물체·세션별로 평균한 뒤 두 세션과 15실물을 동일 가중했다. 평균 pooling 열은 기존 실행에 저장된 물체별 값이다. [기존 개발 결과](../../outputs/smoothie_analysis/selective_seed0/results.json) · [이번 원자료 요약](../../outputs/smoothie_analysis/core50_patch_retrieval/summary.json)','',
        '| 모델 | 평균 pooling mAP | 패치 매칭 mAP | 변화 | 평균 pooling R@1 | 패치 매칭 R@1 | 변화 |','|---|---:|---:|---:|---:|---:|---:|']
    for k in NAMES:
        a=models[k]['mAP'];r=models[k]['recall_at_1']
        lines.append(f"| {name[k]} | {a['pool']:.5f} | {a['patch']:.5f} | {a['gain']:+.5f} | {r['pool']:.2%} | {r['patch']:.2%} | {100*r['gain']:+.2f}%p |")
    lines+=['','## Local의 상대적 이득','','각 행은 Local에서 비교 모델을 뺀 mAP다. 격차 변화는 ‘패치 매칭의 모델 간 차이 − 평균 pooling의 모델 간 차이’다. 구간은 동일한 15실물의 차이를 짝지어 재표집한 95% 백분위 구간이다(10,000회, seed 0). 학습 seed 변동과 새로운 범주에 대한 불확실성은 포함하지 않는다. 세 대비는 탐색적이며 다중비교 보정은 적용하지 않았다.','','| 비교 대상 | 평균 pooling 격차 | 패치 매칭 격차 [95% 구간] | 격차 변화 [95% 구간] | 패치 매칭에서 Local이 앞선 물체 |','|---|---:|---:|---:|---:|']
    for k in ('frozen','control','global'):
        z=contrast['local_minus_'+k]['mAP']
        lines.append(f"| {name[k]} | {z['pool']['mean']:+.5f} | {ci(z['patch'])} | {ci(z['interaction'])} | {z['patch']['objects_positive']}/15 |")
    lines+=['','## 실행 근거','',
        f"실측 비용 확인용 무작위 텐서에서 256개 이미지 쌍의 직접 매칭은 {1000*protocol['cost']['seconds_per_256_pairs']:.2f}ms였다. 두 RTX 4090의 순수 매칭 예상은 {protocol['cost']['expected_wall_matching_s_2gpu']:.1f}초였다. 실제 네 모델의 특징 추출·검색·query 채점 경과시간은 {s['inference_scoring_wall_s']:.1f}초, 평가 규칙 잠금부터 짝지은 집계 완료까지 {s['protocol_lock_to_summary_s']:.1f}초였다. 최고 GPU 할당량은 {s['peak_gpu_GiB']:.1f} GiB였다. 같은 bf16 인코더 출력에서 fp32 정규화, fp16 패치 내적(fp32 누산), fp32 평균을 사용했다. [비용 실측](../../outputs/smoothie_analysis/core50_patch_retrieval/cost.json) · [결과 및 대비](../../outputs/smoothie_analysis/core50_patch_retrieval/summary.json)",'',
        '범주별 전체 점수 행렬, query별 AP·R@1, 물체별 세션 점수는 각 모델 폴더에 보존했다. 같은 순서의 고정 분할에서 재집계할 수 있다. '+
        ' · '.join(f"[{name[k]}](../../outputs/smoothie_analysis/core50_patch_retrieval/{k}/result.json)" for k in NAMES)]
    lines[2:2]=['**결론.** Local의 검색 mAP는 직접 매칭에서 0.34304로 가장 높았고, 같은 모델의 평균 pooling보다 15개 물체 모두에서 개선됐다. 학습한 세 모델 모두 Frozen보다 판독 변경의 이득이 컸다. Local과 Control의 격차 변화는 +0.00074, Local과 Global의 격차 변화는 −0.00085이고 두 물체 단위 구간 모두 0을 포함한다. 국소 대응으로 학습한 특징을 검색에서 직접 활용하는 후속 연구의 근거는 있다. 이 결과만으로 Local 고유의 검색 이득을 확정하거나 기존 미충족 기준(ABO 범주 보존)을 대체할 근거는 부족하다. 기존 seed 0 판정 5/6을 유지한다.','']
    (ROOT/'docs/plans/2026-11-27_core50_patch_retrieval_KO.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
