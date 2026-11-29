from pathlib import Path
import json
ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'outputs/smoothie_analysis/navi_external_seed0'
NAMES=dict(frozen='Frozen DINOv2',control='Correspondence Control',local='Local Smoothness')
NAMES['global']='Global Smoothness'
def main():
    s=json.loads((OUT/'results.json').read_text());models=s['models'];c=s['local_minus']
    lines=['# NAVI 실사 외부 진단 · Selective Smoothness seed 0','',
        'Frozen 기준 모델과 seed 0 학습 모델 세 개를 기존 31실물·470개 유효 이미지 쌍에서 비교했다. 이 문서의 수치는 외부 전이 진단이다. 기존 개발 확대 판정은 5/6이며 ALOI는 미개봉이다. [사전 고정 규칙·대상 ID·체크포인트 해시](../../outputs/smoothie_analysis/navi_external_seed0/protocol.json) · [집계 결과](../../outputs/smoothie_analysis/navi_external_seed0/results.json)','',
        'Local은 Control과 Global 각각에 비해 동일 표면의 특징 거리를 12.09%, 10.68% 줄였다. 두 비교 모두 31개 물체 전부에서 거리가 줄었다. PCK@14는 각각 1.02%p, 1.06%p 상승했다(29/31, 30/31물체). 두 대비에서 평균 정답 역순위도 개선됐지만 최고 정답과 최고 오답의 cosine 차이는 약 0.0013 작아졌다. 따라서 확인된 구별 능력의 개선은 정답 패치의 검색 순위에 해당한다.','',
        '상대 회전 오차는 Frozen보다 2.37° 낮았고 두 학습 대조군과는 0.05° 이내 차이였다. 현재 근거는 실제 표면 대응의 소폭 개선에 대해 별도 seed로 재현성을 검토할 수준이다. Pose 성능을 목적으로 실험을 확대할 추가 이득은 관찰되지 않았다. 470쌍 전부 기하 중첩이 2/3 이상이며, 이 패널은 이번 모델 비교로 노출됐다.','',
        '## 표면 안정성과 대응','',
        '| 모델 | 정렬 제곱거리 ↓ | 정렬 P95 ↓ | PCK@14 ↑ | 픽셀 오차 ↓ | 최고 정답−최강 오답 cosine ↑ | 정답 역순위 ↑ |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for k,name in NAMES.items():
        a=models[k];lines.append(f"| {name} | {a['aligned']:.5f} | {a['p95']:.5f} | {a['pck']:.2%} | {a['endpoint_px']:.2f} | {a['margin']:.5f} | {a['mrr']:.5f} |")
    lines+=['','기존 foreground mask 기반 정사각 crop(긴 변×1.25), 336×336 RGB, 변환된 K와 양방향 가시 표면 정답을 사용했다. 881개 고유 프레임의 940방향에서 92,825개 표면 대응을 읽었다. 두 이미지의 동일 표면 좌표에서 patch token을 bilinear 보간한 뒤 L2 정규화해 제곱거리를 계산했다. P95는 물체·쌍·방향을 동일하게 가중한 전체 점의 분위수다.','',
        '검색 후보는 센서 안에 있고 중심에 유효한 전경 깊이가 있는 타깃 패치 중심 전부다. 검색 최고점이 정답에서 14픽셀 이내이면 PCK 성공이다. 같은 후보 집합에서 14픽셀 이내 최고 cosine과 바깥 최고 cosine의 차이를 구했다. 역순위는 같은 점수의 오답을 앞에 둔다.','',
        '## 기하 기반 상대 pose','',
        '| 모델 | 추정 실패 방향 / 940 | 물체 평균 실패율 | 성공 시 회전 오차 ↓ | 실패 포함 오차 ↓ | 5° 이내 ↑ | 10° 이내 ↑ | 무회전보다 정확한 비율 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for k,name in NAMES.items():
        a=models[k];lines.append(f"| {name} | {a['failed_directions']} | {a['failure']:.2%} | {a['rotation_solved']:.2f}° | {a['rotation_failure_penalized']:.2f}° | {a['acc5']:.2%} | {a['acc10']:.2%} | {a['better_than_identity']:.2%} |")
    lines+=['',f"Source의 정답 공통 가시점과 깊이로 3D점을 복원하고 target 검색 결과로 EPNP-RANSAC을 풀었다(최대 1,000회, 7px, 신뢰도 .999, inlier LM 1회). GT 타깃 좌표와 상대 pose는 해 추정에 제공하지 않았다. 유한한 해와 양의 깊이를 가진 6개 이상의 최종 inlier를 요구했다. 해 실패에는 회전 가능 범위의 상한 180°를 부여했으므로 성공 조건부 오차·실패율·실패 포함 5°/10° 성공률을 분리했다. 같은 패널에서 무회전 예측의 평균 오차는 **{models['local']['identity']:.2f}°**다. 진단 범위는 물체 중심 관측각 차이 [2°,10°)와 미리 알려진 공통 가시 source 점으로 한정된다. 이는 임의 장면의 무조건부 pose 추정 성능과 다르다.",'','## 물체별 짝지은 차이','',
        '아래 차이는 Local−비교 모델이다. 거리와 회전 오차는 음수, PCK와 margin은 양수일 때 Local에 유리하다. 95% 구간은 31개 실물의 paired bootstrap 10,000회다. 여섯 주 대비(두 대조군×거리·PCK·실패 포함 회전 오차)의 양측 부호 무작위화 p값에는 Holm 보정을 적용했다. 나머지는 기술적 비교다.','',
        '| 대상 | 지표 | 차이 [95% 구간] | 29개 촬영 성분 재표집 구간 | Holm p |','|---|---|---:|---:|---:|']
    for k in ('control','global','frozen'):
        for m,lab,factor in [('aligned','정렬 거리',1),('pck','PCK (%p)',100),('margin','cosine margin',1),('rotation_failure_penalized','실패 포함 회전 오차 (°)',1),('rotation_common_solved','양쪽 모두 성공한 방향의 오차 (°)',1),('acc10','10° 이내 (%p)',100),('failure','실패율 (%p)',100)]:
            x=c[k][m];v=x['diff']*factor;lo,hi=[w*factor for w in x['ci']];cl,ch=[w*factor for w in x['cluster_ci']]
            hp=f"{x['holm_p']:.5f}" if 'holm_p' in x else '—'
            lines.append(f"| {NAMES[k]} | {lab} | {v:+.5f} [{lo:+.5f}, {hi:+.5f}] | [{cl:+.5f}, {ch:+.5f}] | {hp} |")
    lines+=['','공유 촬영의 영향을 확인하기 위해 29개 촬영 연결 성분을 묶어서 다시 재표집했다. 이 구간들의 모집단은 물체 또는 촬영이며 학습 seed는 하나다. 성공 모델만 다른 분모에서 비교하는 효과를 점검하기 위해 두 모델 공통 성공 방향도 별도 집계했다.','',
            '## 중첩 범위와 실행 비용','',
            '| 기하 중첩 | 기존 31물체의 고정 작은 각도 패널에서 유효/전체 쌍 | Local PCK |','|---|---:|---:|']
    for key,label in [('low','1/3 미만'),('mid','1/3 이상 2/3 미만'),('high','2/3 이상')]:
        r=s['coverage'][key];v=r['metrics']['pck']
        lines.append(f"| {label} | {r['eligible_pairs']}/{r['candidate_pairs']} | "+(f"{v:.2%}" if v is not None else '자료 없음')+' |')
    lines+=['',f"점수 개봉 전 예상은 2–8분이었다. 두 RTX 4090에서 실제 특징 추출·대응 검색·pose 평가 경과시간은 {s['scoring_wall_s']:.1f}초, 규칙 잠금부터 최종 집계까지는 {s['lock_to_results_s']:.1f}초였다. 추가 학습·다운로드·렌더링은 0회다.",'',
            '모델별 물체 점수와 촬영 중첩별 집계를 보존했다. '+ ' · '.join(f"[{v}](../../outputs/smoothie_analysis/navi_external_seed0/{k}/metrics.json)" for k,v in NAMES.items())]
    (ROOT/'docs/plans/2026-11-27_navi_external_diagnostic_KO.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
