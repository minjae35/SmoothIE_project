# scripts/ 구조

2026-12-05에 두 번 정리했다. 정리 직전 커밋은 `5ac9044`다. 2026-12-06에 남은 66개를 다시 검토했고 지금 구조로 마무리했다.

## 폴더

| 위치 | 넣는 것 |
|---|---|
| `scripts/data/<dataset>/` | 자료 내려받기, 준비, 점검. 특정 실험에 묶이지 않는 것 |
| `scripts/experiments/<experiment>/` | 학습 방법 실험의 학습·평가·pilot과 그 실험만 쓰는 진단 |
| `scripts/analysis/<name>/` | 공유하는 분석 코드 |
| `scripts/analysis/local/<name>/` | 인스턴스 전용 감사 코드 (git 제외) |
| `scripts/` 바로 아래 | 고정된 예전 파일. 새 파일을 두지 않는다 |
| `src/smoothie/<package>/` | 여러 실험이 같이 쓰는 코드 |

`data`, `experiments`, `analysis` 아래 파일은 깊이가 같다. 저장소 루트는 `Path(__file__).resolve().parents[3]`이다(`analysis/local/<name>/`은 `parents[4]`).

## 규칙

1. 새 스크립트는 실험 하나에 폴더 하나를 만들어 넣는다. `scripts/` 바로 아래와 `scripts/analysis/` 바로 아래에는 새 파일을 두지 않는다.
2. 폴더 이름은 `outputs/` 아래 산출물 폴더 이름과 맞춘다.
3. 둘 이상의 폴더가 쓰는 코드는 `src/smoothie/`에 둔다. 다른 폴더의 스크립트를 import해야 하면 그 폴더를 `sys.path`에 직접 넣는다. 예: `sys.path.insert(0, str(ROOT / "scripts" / "data" / "abo"))`.
4. `scripts/` 바로 아래 모듈은 지금처럼 `sys.path.insert(0, str(ROOT / "scripts"))` 뒤에 이름으로 import한다.
5. 현재 해시가 기록(protocol, report, manifest, receipt, lock, 코드 안의 digest)에 남은 파일은 내용을 바꾸지 않는다. 자기 위치로 경로를 계산하지 않는 파일은 바이트 그대로 옮길 수 있다. 내용을 바꿔야 하면 새 파일을 만든다.
6. 파일을 옮기기 전에 `outputs/`, `docs/`와 코드 전체에서 그 파일의 sha256과 이름을 검색한다. 확장자를 가리지 않고 검색한다(`docs/records/migration_manifest.tsv` 포함).
7. 파일을 옮기면 이 문서의 표에 옛 경로와 새 경로를 적는다. 과거 기록과 protocol 문서 안의 경로는 고치지 않는다.
8. `analysis/`와 `analysis/local/`에 같은 이름의 폴더를 새로 만들지 않는다. 지금 겹치는 이름은 모두 symlink 별칭이고 실제 파일은 한쪽에만 있다.
9. 옮긴 뒤의 점검은 스크립트를 실행하지 않는 정적 검사로 한다. 실행이 필요한 검증은 `AGENTS.md`의 검증 규칙을 따른다.

## 실행

대부분은 경로만 바뀐다. `python scripts/train_smoothie.py`는 `python scripts/experiments/smoothie_train/train_smoothie.py`가 된다.

바이트 그대로 옮긴 파일 중 다음 5개는 자체 경로 설정이 없어서 `PYTHONPATH=scripts`를 붙여야 실행된다.

```bash
PYTHONPATH=scripts python scripts/experiments/gaussian_retrieval/eval_abo_viewpoint_gap.py
```

- `experiments/gaussian_retrieval/eval_abo_viewpoint_gap.py`, `eval_gaussian_retrieval.py`
- `experiments/toybox_external/eval_toybox_external.py`
- `experiments/object_aware/prepare_object_aware_motion.py`, `prepare_real_capture_subset.py`

`experiments/object_aware/eval_object_aware_pair.py`와 `eval_real_capture_pair.py`는 옮기기 전과 같이 `PYTHONPATH=src`가 필요하다. 모든 스크립트는 `PYTHONPATH=scripts:src`를 붙여도 동작한다.

protocol 문서(`docs/plans/*.md`)에 적힌 명령은 옛 경로다. 문서의 해시가 lock에 걸려 있어 고치지 않았다. 아래 표로 새 경로를 찾는다.

## `scripts/` 바로 아래에 남은 66개

2026-12-06에 다시 검토했고 옮기지 않기로 했다. Python 65개와 `formation_tmux.sh`다. 이 영역은 고정이다. 새 파일을 두지 않고, 있는 파일은 고치거나 옮기지 않는다.

66개는 서로를 이름으로 import한다. `scripts/`를 `sys.path`에 넣은 뒤 `import pilot_whole_partial`처럼 부른다. 다른 폴더의 코드도 같은 방식으로 이 파일들을 쓴다. 그래서 한 파일을 옮기면 그 파일을 부르는 코드를 모두 고쳐야 하는데, 그중 상당수는 해시가 기록에 남아 있어 고칠 수 없다.

### 묶음

| 묶음 | 수 | 해시가 실험 기록에 있음 | 이전 목록에만 있음 | 기록 없음 |
|---|---|---|---|---|
| 기준 평가와 checkpoint 선택 | 2 | 0 | 1 | 1 |
| Whole+Partial, constrained, distill, 2차 차분 pilot | 6 | 1 | 5 | 0 |
| catalog adapter | 3 | 1 | 2 | 0 |
| feature cache, 시간 필터, target feature | 6 | 1 | 5 | 0 |
| instance-aware 학습과 평가 | 9 | 2 | 6 | 1 |
| 표현 궤적 분석 | 3 | 0 | 3 | 0 |
| smooth_representation_v1 | 16 | 14 | 0 | 2 |
| Formation SSL v3 | 21 | 11 | 0 | 10 |
| 합계 | 66 | 30 | 22 | 14 |

"이전 목록"은 `docs/records/migration_manifest.tsv`(2026-11-27의 인스턴스 전체 파일 목록)이다.

### 현재 위치에 두는 이유

파일별 표의 "이유" 열에 아래 기호를 쓴다.

| 기호 | 뜻 | 파일 수 |
|---|---|---|
| H | 현재 SHA256이 lock, receipt, 결과 파일에 적혀 있다. 내용을 바꿀 수 없다 | 30 |
| P | 기록에 `scripts/<파일명>` 경로도 함께 적혀 있다. 바이트를 그대로 옮겨도 경로로 다시 읽는 확인이 깨질 수 있다 | 23 |
| M | 현재 SHA256이 이전 목록과 일치한다. 이 일치를 지킬지는 정하지 않았다 | 22 |
| L | 해시가 기록된 다른 코드가 `scripts/`에서 이름으로 import한다. 그 코드를 고칠 수 없으므로 이 자리에 있어야 한다 | 37 |
| K | `outputs/`에 보관된 코드가 같은 방식으로 import한다 | 9 |
| R | `Path(__file__).resolve().parents[1]`처럼 자기 위치로 경로를 계산한다. 옮기려면 내용을 고쳐야 한다 | 38 |
| G | 해시가 기록된 코드가 쓰지 않아 옮길 여지는 있다. 같은 묶음의 나머지가 남으므로 묶음을 갈라놓지 않으려고 둔다 | 21 |

묶음을 옮기려면 Formation 종료 처리, `.pth` 경로, 해시 재발급 가운데 필요한 결정이 먼저 있어야 한다. 검토 내용은 인스턴스의 `docs/reports/2026-12-06_scripts_root_plan_review_KO.md`에 있다.

### 파일별 색인

"쓰는 루트 모듈"은 이 파일이 import하는 `scripts/` 바로 아래 모듈이다. "부르는 코드"는 이 파일을 import하는 파일의 수이고, 괄호 안은 그중 해시가 기록된 코드와 `outputs/`에 보관된 코드의 수다. 소스를 읽어서 센 값이다.

#### 기준 평가와 checkpoint 선택 (2개)

| 파일 | 역할 | 쓰는 루트 모듈 | 부르는 코드 | 이유 |
|---|---|---|---|---|
| `eval_frozen_baseline.py` | Frozen DINOv2와 supervised ViT 기준 평가. 여러 평가가 여기의 encoder·평가 함수를 쓴다 | - | 15 (1, 0) | M L R |
| `select_smoothie.py` | 미리 정한 checkpoint 5개 채점 (test와 DAVIS는 열지 않음) | eval_frozen_baseline | 10 (1, 0) | L R |

#### Whole+Partial, constrained, distill, 2차 차분 pilot (6개)

| 파일 | 역할 | 쓰는 루트 모듈 | 부르는 코드 | 이유 |
|---|---|---|---|---|
| `pilot_whole_partial.py` | Whole+Partial pilot과 Whole+Whole 대조. 모델·자료 적재 함수의 출처로 가장 많이 import된다 | pilot_catalog_ma5_train | 97 (14, 12) | H P L K R |
| `pilot_constrained_whole.py` | Whole+Whole spin 분류에 5° 거리 hinge 하나를 더한 pilot | pilot_whole_partial | 6 (0, 0) | M R G |
| `eval_constrained_official.py` | 고정된 constrained checkpoint의 ABO 검증과 CORe50 개발 평가 | eval_frozen_baseline, pilot_whole_partial, select_smoothie | 5 (1, 0) | M L R |
| `pilot_smooth_distill.py` | smoothness 기반 self-distillation 500-step pilot | eval_constrained_official, eval_frozen_baseline, pilot_constrained_whole, pilot_whole_partial, select_smoothie | 34 (1, 0) | M L R |
| `pilot_second_order.py` | 잠긴 Proposed checkpoint에서 시작하는 2차 차분 500-step pilot | analyze_core50_trajectory, cache_anchor_motion, pilot_smooth_distill, pilot_whole_partial, readout_data | 43 (4, 0) | M L R |
| `pilot_equivariant_split.py` | Frozen CLS를 identity와 순환 viewpoint 코드로 나누는 pilot | analyze_representation_geometry, pilot_smooth_distill, pilot_whole_partial | 3 (0, 0) | M R G |

#### catalog adapter (3개)

| 파일 | 역할 | 쓰는 루트 모듈 | 부르는 코드 | 이유 |
|---|---|---|---|---|
| `pilot_catalog_adapter.py` | catalog→spin 잔차 adapter 500-step pilot | - | 3 (1, 0) | M L R |
| `pilot_catalog_ma5_train.py` | 위 adapter를 spin gallery의 MA-5로 학습 | pilot_catalog_adapter | 7 (6, 0) | H P L R |
| `eval_catalog_retrieval.py` | 저장된 internal-dev feature 최적화 결과의 catalog retrieval | cache_anchor_motion, eval_temporal_cache, pilot_smooth_distill, pilot_whole_partial | 3 (0, 0) | M R G |

#### feature cache, 시간 필터, target feature (6개)

| 파일 | 역할 | 쓰는 루트 모듈 | 부르는 코드 | 이유 |
|---|---|---|---|---|
| `cache_anchor_motion.py` | anchor·motion loss용 feature cache와 점검. 캐시 적재 함수의 출처 | analyze_core50_trajectory, pilot_equivariant_split, pilot_smooth_distill, pilot_whole_partial, readout_data | 83 (13, 4) | M L K R |
| `readout_data.py` | 16-tap readout용 CLS cache와 CORe50 개발 시퀀스 적재 | - | 43 (10, 9) | H P L K R |
| `eval_temporal_cache.py` | 캐시된 Proposed CLS 시퀀스에서 시간 필터 채점 | cache_anchor_motion, pilot_second_order | 15 (0, 0) | M R G |
| `eval_fourier_proposed.py` | 캐시된 Proposed CLS 시퀀스의 2차 Fourier 평가 | cache_anchor_motion, eval_temporal_cache, pilot_second_order | 19 (3, 0) | M L R |
| `optimize_target_features.py` | 캐시된 Proposed feature를 직접 최적화 (네트워크 갱신 없음) | cache_anchor_motion, eval_fourier_proposed, eval_temporal_cache, pilot_second_order | 2 (0, 0) | M R G |
| `distill_target_features.py` | Stage-1 target feature를 단일 이미지 student로 증류 | analyze_core50_trajectory, cache_anchor_motion, eval_fourier_proposed, eval_temporal_cache, optimize_target_features, pilot_second_order, pilot_smooth_distill, pilot_whole_partial, readout_data | 15 (0, 0) | M R G |

#### instance-aware 학습과 평가 (9개)

| 파일 | 역할 | 쓰는 루트 모듈 | 부르는 코드 | 이유 |
|---|---|---|---|---|
| `train_instance_aware.py` | instance-aware A+B 설계의 Control·Candidate 250-step 학습. 학습 루프의 출처 | cache_anchor_motion, distill_target_features, eval_fourier_proposed, pilot_second_order, pilot_smooth_distill, pilot_whole_partial | 51 (13, 3) | L K R |
| `eval_instance_aware_retrieval.py` | 저장된 100-step checkpoint의 CORe50 탐색 평가 | analyze_core50_trajectory, cache_anchor_motion, eval_fourier_proposed, pilot_whole_partial, readout_data, train_instance_aware | 27 (7, 0) | M L R |
| `eval_instance_aware_multiview.py` | 100-step 모델의 multiview 범주 인식 탐색 평가 | cache_anchor_motion, eval_instance_aware_retrieval, pilot_whole_partial, train_instance_aware | 9 (1, 0) | H P L R |
| `eval_instance_aware_hmdb51.py` | 100-step 모델의 HMDB51 action readout 탐색 평가 | cache_anchor_motion, eval_instance_aware_multiview, eval_instance_aware_retrieval, pilot_whole_partial, train_instance_aware | 17 (5, 6) | H P L K R |
| `eval_predictability.py` | internal-dev CLS cache에서 다음 view 예측 탐색 평가 | cache_anchor_motion, eval_instance_aware_retrieval, pilot_whole_partial, train_instance_aware | 8 (3, 0) | M L R |
| `eval_task_vector.py` | task vector 점검 (Proposed + Candidate100 − Control100) | analyze_core50_trajectory, cache_anchor_motion, eval_fourier_proposed, eval_instance_aware_hmdb51, eval_instance_aware_multiview, eval_instance_aware_retrieval, pilot_second_order, pilot_whole_partial, readout_data, train_instance_aware | 5 (0, 2) | M K R |
| `train_intermediate_preservation.py` | 블록 9~11의 공분산 항을 LDIFS로 바꾼 100-step 쌍 학습 | cache_anchor_motion, eval_instance_aware_retrieval, pilot_second_order, pilot_whole_partial, train_instance_aware | 3 (0, 0) | M R G |
| `eval_intermediate_downstream.py` | intermediate-preservation 쌍의 predictability와 downstream readout | analyze_core50_trajectory, cache_anchor_motion, eval_instance_aware_hmdb51, eval_instance_aware_multiview, eval_instance_aware_retrieval, eval_predictability, eval_task_vector, pilot_whole_partial, readout_data, train_instance_aware | 3 (0, 0) | M R G |
| `train_abo_only_2000.py` | ABO만으로 2000-step Control·Candidate 학습 | cache_anchor_motion, eval_instance_aware_retrieval, pilot_second_order, pilot_whole_partial, train_instance_aware, train_intermediate_preservation | 3 (0, 0) | M R G |

#### 표현 궤적 분석 (3개)

| 파일 | 역할 | 쓰는 루트 모듈 | 부르는 코드 | 이유 |
|---|---|---|---|---|
| `analyze_core50_trajectory.py` | CORe50 개발 영상의 lag-1 기하 분석 (학습 없음) | pilot_smooth_distill, pilot_whole_partial, readout_data | 27 (5, 6) | M L K R |
| `analyze_representation_geometry.py` | 기존 표현의 궤적 기하 분석 (학습 없음) | pilot_smooth_distill, pilot_whole_partial | 4 (0, 0) | M R G |
| `analyze_trajectory_predictability.py` | 직선성·규칙성과 predictability를 묶어 보는 분석 (학습 없음) | cache_anchor_motion, eval_fourier_proposed, eval_intermediate_downstream, eval_predictability, pilot_second_order, pilot_whole_partial, train_instance_aware | 2 (1, 0) | M L R |

#### smooth_representation_v1 (16개)

| 파일 | 역할 | 쓰는 루트 모듈 | 부르는 코드 | 이유 |
|---|---|---|---|---|
| `smooth_representation_data.py` | 학습 전용 manifest와 feature bank | cache_anchor_motion, eval_instance_aware_retrieval, pilot_catalog_ma5_train, pilot_whole_partial, smooth_representation_groups, train_instance_aware | 22 (11, 0) | H P L R |
| `smooth_representation_groups.py` | catalog 제품 유형의 독립성 그래프 | smooth_representation_data | 4 (1, 0) | H P L |
| `smooth_representation_schedule.py` | 군과 무관한 결정적 index schedule | smooth_representation_data | 4 (3, 0) | H P L |
| `smooth_representation_pilot.py` | 캐시 feature 위의 잔차 head pilot (군마다 한 궤적) | smooth_representation_data, smooth_representation_schedule, train_instance_aware | 7 (3, 0) | H P L |
| `smooth_representation_power.py` | 과거 paired 단위로 본 사전 민감도 | smooth_representation_data | 0 | H P |
| `smooth_representation_receipt.py` | 끝난 여섯 궤적 확인과 예산 가정 기록 (모델 추론 없음) | smooth_representation_data | 0 | G |
| `audit_smooth_representation_exclusions.py` | 학습 SHA 기록과 split metadata로 과거 grouping 재구성 | smooth_representation_data, smooth_representation_groups | 3 (3, 0) | L |
| `size_smooth_representation_cohorts.py` | 과거 paired 단위 수 계획 | audit_smooth_representation_exclusions, smooth_representation_data | 0 | H P |
| `prepare_smooth_representation_main.py` | 검토된 cohort 구성과 기존 feature bank 재사용 | audit_smooth_representation_exclusions, smooth_representation_data, smooth_representation_schedule | 4 (2, 0) | H P L |
| `prepare_smooth_representation_public_cohort.py` | 공급자가 준 OmniObject3D ID 목록 작성 (이미지 미사용, 네트워크 코드 있음) | - | 0 | H P R |
| `cache_smooth_representation_dev.py` | 고정 개발 과제 세 개의 모델 독립 입력 구성 | analyze_core50_trajectory, cache_anchor_motion, eval_instance_aware_hmdb51, eval_instance_aware_retrieval, prepare_smooth_representation_main, readout_data, smooth_representation_data, train_instance_aware | 5 (3, 0) | H P L |
| `cache_smooth_representation_references.py` | 고정 채점기에 필요한 과거 Frozen 기준 feature 복원 | cache_anchor_motion, cache_smooth_representation_dev | 0 | H P |
| `run_smooth_representation.py` | 잠긴 준비·캐시·검증·seed 0 pilot 실행 | smooth_representation_data, smooth_representation_pilot | 0 | H P |
| `train_smooth_representation_main.py` | A~F 동기 학습 (중단 판단에는 curve monitor 산출물만 사용) | audit_smooth_representation_exclusions, prepare_smooth_representation_main, smooth_representation_data, smooth_representation_pilot, smooth_representation_schedule, train_instance_aware | 0 | H P R |
| `eval_smooth_representation_main.py` | monitor endpoint 확정 뒤 고정 개발 protocol 평가. 다른 실험의 평가가 이 채점기를 쓴다 | cache_anchor_motion, cache_smooth_representation_dev, eval_fourier_proposed, eval_instance_aware_retrieval, eval_predictability, pilot_second_order, readout_data, smooth_representation_pilot, summarize_smooth_representation, train_instance_aware | 40 (9, 9) | H P L K |
| `summarize_smooth_representation.py` | 잠긴 효과 크기와 군집 불확실성 요약 | cache_smooth_representation_dev, eval_fourier_proposed, eval_instance_aware_retrieval, eval_smooth_representation_main | 19 (3, 2) | H P L K |

#### Formation SSL v3 (21개)

| 파일 | 역할 | 쓰는 루트 모듈 | 부르는 코드 | 이유 |
|---|---|---|---|---|
| `formation_ssl.py` | Formation v3 모델과 한 번의 update | formation_progress, train_instance_aware | 10 (5, 0) | H P L |
| `formation_batches.py` | 군과 무관한 schedule과 epoch마다 새로 뽑는 RGB 관측 쌍 | formation_crop_cache, formation_progress, pilot_whole_partial | 10 (5, 0) | H L |
| `formation_progress.py` | update loop의 rank-0 진행 상태 | - | 3 (3, 0) | H L |
| `formation_baseline.py` | C 품질 gate용 고정 monitor panel과 semantic 1-NN | formation_abo_lock, formation_batches | 5 (2, 0) | H L |
| `formation_retrieval.py` | 15-object 개발 cohort의 retrieval (기본·보조 조명) | - | 4 (3, 0) | H P L |
| `formation_cost.py` | v3 end-to-end 부수 시간 측정 | analyze_core50_trajectory, eval_instance_aware_hmdb51, eval_smooth_representation_main, formation_abo_lock, formation_baseline, formation_batches, formation_retrieval, formation_ssl, pilot_whole_partial, readout_data | 2 (2, 0) | H L |
| `formation_preflight.py` | 실제 dual-GPU 시간 측정 한 번 (두 dataset lock 봉인 뒤) | formation_abo_lock, formation_batches, formation_cost, formation_progress, formation_ssl | 2 (2, 0) | H L R |
| `formation_abo_lock.py` | 검토된 metadata에서 v3 ABO pool 재현 | - | 18 (7, 0) | L R |
| `formation_crop_cache.py` | 결정적 128px ABO 입력 cache | formation_abo_lock, pilot_whole_partial | 4 (2, 0) | H L |
| `formation_crop_restore.py` | 지워진 crop cache를 receipt 기준 그대로 재구성 | formation_abo_lock, formation_crop_cache, pilot_whole_partial | 0 | R G |
| `formation_imagenet_ranges.py` | ILSVRC2012 class TAR에서 선택한 member만 읽기 (네트워크 코드 있음) | - | 5 (0, 0) | G |
| `formation_imagenet_lock.py` | 승인된 ILSVRC2012 train tree에서 v3 role 목록 구성 | formation_abo_lock, formation_imagenet_ranges | 1 (0, 0) | G |
| `formation_id_subset.py` | 승인된 ID 순위 ImageNet 개정분 요청 (네트워크 코드 있음) | formation_abo_lock, formation_imagenet_ranges | 3 (0, 0) | G |
| `formation_protection.py` | 공급자 metadata만으로 보호 대상 ABO identity 감사 (네트워크 코드 있음) | formation_abo_lock, smooth_representation_data, smooth_representation_groups | 3 (0, 0) | G |
| `formation_seal.py` | GPU 할당 전 ImageNet RGB와 metadata 대체물 확인 | formation_abo_lock, formation_crop_cache, formation_id_subset, formation_protection | 0 | G |
| `prepare_formation_expanded.py` | 봉인된 ImageNet parent pool에서 쓰지 않은 member만 구체화 (네트워크 코드 있음) | formation_abo_lock, formation_id_subset, formation_imagenet_ranges, formation_protection | 0 | G |
| `check_formation_update.py` | 짧은 batch로 하는 CPU 구현 점검 | formation_abo_lock, formation_batches, formation_ssl | 0 | G |
| `restore_formation_runtime.py` | 과거 Formation 실행의 소스 복원 (이미지 미사용, 실행 없음) | - | 1 (0, 0) | R G |
| `train_formation_ssl.py` | 잠긴 preflight 통과 뒤 seed 0 본 학습 | formation_abo_lock, formation_baseline, formation_batches, formation_cost, formation_crop_cache, formation_preflight, formation_ssl | 0 | H P R |
| `eval_formation_ssl.py` | v3 endpoint 셋 통과 뒤 등록된 개발 panel 인코딩 | analyze_core50_trajectory, eval_instance_aware_hmdb51, eval_smooth_representation_main, formation_abo_lock, formation_batches, formation_preflight, formation_ssl, pilot_whole_partial, readout_data | 2 (1, 0) | H P L R |
| `formation_tmux.sh` | preflight와 본 학습을 tmux에서 띄우는 launcher | - | 0 | H G |

## `analysis/`와 `analysis/local/`의 같은 이름 폴더

내용이 중복된 파일은 없다. 전부 한쪽이 다른 쪽을 가리키는 symlink다(45개, 깨진 것 없음). 과거 기록과 일부 코드가 `analysis/local/<name>/...` 경로를 쓰고 있어서 그대로 뒀다.

| 이름 | 실제 파일 | 별칭 |
|---|---|---|
| core50_patch_retrieval, data_quality, mef_compare, navi_external_seed0, object_crop, selective_davis, selective_half, selective_replication, selective_seed0 | `analysis/<name>/` (git 추적) | `analysis/local/<name>/` 안의 파일별 symlink |
| surface_stage, ucf_curriculum | `analysis/<name>/` (git 추적) | `analysis/local/<name>` 폴더 symlink |
| vsr_budget의 `verify_pts.py`, `check_pixels.py` | `analysis/local/vsr_budget/` (git 제외) | `analysis/vsr_budget/` 안의 symlink 2개 (git 제외) |

## 2026-12-05 2차 이동 (18개)

옛 위치는 모두 `scripts/<파일명>`이다. `*`는 바이트를 그대로 둔 파일이다(7개). 정리 전·후 sha256은 인스턴스의 `outputs/_archive/scripts_reorg_2026-12-05/stage1/mapping.json`에 있다.

| 새 폴더 | 내용 | 옮긴 파일 |
|---|---|---|
| `scripts/experiments/object_aware/` | object-aware pair와 real-capture pair의 준비·학습·평가 | `diagnose_object_aware_sessions.py`, `eval_object_aware_pair.py`, `eval_real_capture_pair.py`*, `prepare_object_aware_motion.py`*, `prepare_real_capture_subset.py`*, `train_object_aware_pair.py`, `train_real_capture_pair.py` |
| `scripts/experiments/smooth_representation/` | smooth_representation_v1의 보조 평가 (secondary cohort, Co-Settle, Frozen–B midpoint, gallery 민감도) | `eval_abo_secondary_objects.py`, `eval_co_settle_dev.py`, `eval_frozen_b_midpoint.py`, `lock_smooth_secondary_views.py`, `smooth_gallery_sensitivity.py` |
| `scripts/experiments/gaussian_retrieval/` | Gaussian noise retrieval, ABO viewpoint gap 평가와 receipt 확인 | `eval_abo_viewpoint_gap.py`*, `eval_gaussian_retrieval.py`*, `evaluator_receipts.py`*, `verify_gaussian_references.py` |
| `scripts/experiments/toybox_external/` | Toybox 외부 검증의 자료 수집과 평가 | `eval_toybox_external.py`*, `fetch_toybox_external.py` |

바뀐 것은 경로를 다루는 줄뿐이다.

- 자체 경로 설정이 없던 10개에 `sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))`를 넣었다(필요하면 `import sys`, `from pathlib import Path`도). 옮기기 전과 같은 명령 형태로 실행된다.
- `eval_object_aware_pair.py`는 `experiments/smooth_representation`도 경로에 넣는다(`eval_abo_secondary_objects`를 import한다).
- `fetch_toybox_external.py`: 저장소 루트 `parents[1]` → `parents[3]`.
- `train_real_capture_pair.py`: 형제 파일 3개를 hash하는 경로 `ROOT/'scripts'/s` → `ROOT/'scripts/experiments/object_aware'/s`.
- 옮기지 않은 파일 `scripts/analysis/object_aware_identity/train_pair.py`: `sys.path`에 `scripts/experiments/object_aware` 추가.

## 2026-12-05 1차 이동 (81개)

옛 위치는 모두 `scripts/<파일명>`이다. 정리 전 내용은 `git show 5ac9044:scripts/<파일명>`으로 볼 수 있다. 정리 전·후 sha256은 인스턴스의 `outputs/_archive/scripts_reorg_2026-12-05/mapping.json`에 있다.

| 새 폴더 | 내용 | 옮긴 파일 |
|---|---|---|
| `scripts/data/uw_rgbd/` | UW RGB-D 압축 해제·색인, 물체 단위 split | `prepare_data.py`, `make_split.py` |
| `scripts/data/abo/` | ABO 내려받기, spin 준비, 폴더 배치 | `download_abo.py`, `prepare_abo.py`, `organize_abo_layout.py` |
| `scripts/data/walking_tours/` | Walking Tours frame 추출 | `prepare_walking_tours.py` |
| `scripts/data/assembly101/` | Assembly101 내려받기·준비·동기 점검 (manifest 포함) | `download_assembly101_rgb.py`, `assembly101_rgb_manifest.json`, `prepare_assembly101_rgb.py`, `prepare_assembly101_state.py`, `benchmark_assembly101_prepare.py`, `diagnose_assembly101_sync.py`, `measure_assembly101_visual_sync.py`, `contact_sheet_assembly101_state.py`, `pilot_assembly101_state.py` |
| `scripts/experiments/smoothie_train/` | 초기 전체 fine-tuning 학습 루프와 그 pilot·진단 | `train_smoothie.py`, `launch_smoothie_training.sh`, `eval_split.py`, `check_eval_pipeline.py`, `analyze_feasible_direction.py`, `pilot_cls_smoothness.py`, `pilot_turning.py`, `analyze_smoothness_failure.py`, `analyze_objective_geometry.py`, `analyze_temporal_contrastive.py` |
| `scripts/experiments/masked_center/` | masked-center, feature scale·reweight pilot | `pilot_masked_center.py`, `pilot_feature_reweight.py`, `pilot_feature_scale.py` |
| `scripts/experiments/co3d_lora/` | CO3Dv2 LoRA pilot | `pilot_co3d_lora.py` |
| `scripts/experiments/readout/` | temporal·spatial·relational readout, residual gate pilot | `pilot_temporal_readout.py`, `evaluate_temporal_readout.py`, `pilot_spatial_readout.py`, `pilot_relational_readout.py`, `pilot_residual_gate.py` |
| `scripts/experiments/instance_aware/` | instance-aware 계열 진단, ABO-only 2000 평가 | `analyze_multiview_drop.py`, `diagnose_relational_preservation.py`, `eval_abo_only_2000.py` |
| `scripts/experiments/assembly101/` | Assembly101 학습과 4개 모델 비교 | `train_assembly101.py`, `eval_assembly_quartet.py` |
| `scripts/experiments/target_distill/` | 최적화 target 증류, 5-shift, WiSE-FT, 잔차 진단 | `train_clean_distill.py`, `fit_target_deterministic.py`, `train_trajectory_distill.py`, `train_diagonal_jerk.py`, `diagnose_residual_prediction.py`, `eval_context_residual.py`, `eval_frozen_5shift.py`, `analyze_frozen_5shift_jerk.py`, `eval_wise_ft.py` |
| `scripts/experiments/constrained/` | constrained 최적화 pilot과 5-view 점검 | `pilot_constrained_opt.py`, `audit_constrained_5view.py`, `eval_constrained_5view.py`, `verify_parallel_encode.py` |
| `scripts/experiments/sh64/` | SH 64-family target 렌더·검토·학습 | `check_sh64_math.py`, `select_sh64_families.py`, `sh64_render.py`, `sh64_raster.cu`, `run_sh64_targets.py`, `review_sh64_preservation.py`, `review_fixed_energy_sh.py`, `review_rank_aware_energy.py`, `train_rank_aware_encoder.py`, `analyze_rotation_alignment.py` |
| `scripts/experiments/reference_models/` | 외부 모델 기준 평가 (CroCo v2, EquiCaps, V-JEPA, CARE) | `eval_croco_v2.py`, `eval_equicaps.py`, `eval_vjepa_representation.py`, `pilot_care.py` |
| `scripts/experiments/viewpoint/` | oracle viewpoint, cross-view probe, 대응 검증 | `analyze_oracle_viewpoint.py`, `analyze_robustness_tokens.py`, `probe_cross_view.py`, `validate_real_correspondence.py`, `validate_continuous_correspondence.py` |
| `scripts/experiments/smoothness_protocol/` | smoothness protocol 확정과 metric 점검 | `finalize_smoothness_protocol.py`, `diagnose_metric_validity.py` |
| `scripts/experiments/fourier/` | 전체 spin Fourier 곡선 평가 | `eval_fourier_global.py` |
| `scripts/experiments/task3_final/` | Stage 1 최종 평가 | `eval_task3_final.py` |
| `scripts/experiments/smooth_representation/` | 공개 seed-0 기록 검증 (본체는 루트에 고정) | `verify_research_archive.py` |
| `scripts/experiments/track_guided_ssl/` | track-guided SSL 진입 스크립트 | `stage0_track_guided_ssl.py`, `train_track_guided_ssl.py`, `evaluate_track_guided_ssl.py` |
| `scripts/experiments/crossview_change/` | cross-view change 진입 스크립트 | `run_crossview_change.py` |
| `scripts/experiments/sequential_mnist/` | Sequential MNIST 양성 대조 | `pilot_sequential_mnist.py` |

옮긴 파일에서 바뀐 것은 경로뿐이다.

- 저장소 루트: `parents[1]` → `parents[3]`.
- `assembly101_rgb_manifest.json`, `sh64_raster.cu`, `prepare_assembly101_state.py`, `train_smoothie.py`를 가리키는 경로 문자열 5곳.
- `eval_task3_final.py`에 `scripts/data/abo`를, `eval_assembly_quartet.py`에 `scripts`를 `sys.path`에 넣는 줄 추가.

옮기지 않은 파일 중 경로를 고친 곳:

- `scripts/analysis/assembly101_event_audit/extract.py`: `sys.path`에 `scripts/data/assembly101` 추가
- `scripts/analysis/selective_half/report.py`: `eval_wise_ft.py` 링크
- `src/smoothie/crossview_change/data/continue_stage.py`: `run_crossview_change.py` 경로 2곳
- `tests/`의 `test_assembly101_prepare.py`, `test_assembly101_state.py`, `test_assembly101_visual_sync.py`, `test_oracle_viewpoint.py`, `test_train_pipeline.py`

이 81개 중 62개는 옮기기 전 해시가 `docs/records/migration_manifest.tsv`에 있었고, 그중 58개는 위의 경로 수정으로 해시가 달라졌다. 실험 기록(lock, receipt, 결과 파일)에 해시가 있던 파일은 없다.
