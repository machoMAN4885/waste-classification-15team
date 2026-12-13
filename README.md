# 유기성 vs 재활용 쓰레기 이진 분류 (지식 증류 기반)

컴퓨터비전응용 15조 팀 프로젝트 (류동우, 이새열)

쓰레기 이미지를 **Organic(유기성, O)** 과 **Recyclable(재활용, R)** 로 분류하는 이진 분류 프로젝트입니다.
ResNet18 teacher를 파인튜닝하고, 전공책 스타일의 간단한 CNN student에 **지식 증류(Knowledge Distillation)** 를 적용해
일반 학습 student 와 KD student 를 비교하는 것이 최종 목표입니다.

## 진행 현황

| 단계 | 담당 | 상태 |
|---|---|---|
| 데이터 정리 / 분할 (중복 제거 포함) | 이새열 | 완료 |
| Teacher(ResNet18) 파인튜닝 — freeze / unfreeze 비교 | 이새열 | 완료 |
| 평가 지표(표/그래프) | 이새열 | 완료 |
| Student CNN 구현(S/M), 일반 학습 | 류동우 | 완료 |
| KD 학습, 일반 student vs KD student 비교 | 류동우 | 완료 |
| 직접 촬영 사진(30~40장) 일반화 검증, 데모 UI | 공동 | 진행 예정 |

## 데이터셋

- Kaggle [`techsash/waste-classification-data`](https://www.kaggle.com/datasets/techsash/waste-classification-data) (O / R 2클래스)
- 용량 문제로 저장소에는 포함하지 않았습니다. 아래 둘 중 한 가지 방법으로 준비하세요.
  - **(권장) 분할 완료본 받기**: [Releases `v0.2-data`](https://github.com/machoMAN4885/waste-classification-15team/releases/tag/v0.2-data) 의 `data_split.zip` 을 받아 저장소 루트에서 압축을 풀면 `data/{train,val,test}/{O,R}` 가 생깁니다. 이 경우 `1_data_split.py` 는 실행하지 않아도 됩니다.
  - **원본부터 직접 만들기**: Kaggle 에서 받아 `DATASET/TRAIN/{O,R}`, `DATASET/TEST/{O,R}` 구조로 배치한 뒤 `1_data_split.py` 를 실행합니다.
- 원본 TRAIN/TEST 사이에 **내용이 같은 이미지가 있어서**(MD5 기준) 그대로 다시 나누면 test 로 누수가 생깁니다.
  `1_data_split.py` 가 중복을 제거하고(25,077장 → 24,750장, O/R 양쪽에 있는 1건은 라벨 모호로 제외) 다시 분할합니다.

| 분할 | O | R |
|---|---|---|
| train (70%) | 9,555 | 7,769 |
| val (15%) | 2,047 | 1,665 |
| test (15%) | 2,048 | 1,666 |

클래스 불균형(O 약 55% / R 약 45%)은 클래스 가중 CrossEntropyLoss 로 보정합니다. 클래스 매핑은 `O=0, R=1` 입니다.

## 데이터 전처리

**1) 파일 정리 — `1_data_split.py` (결과가 `data/` 에 저장됨)**

1. `DATASET/TRAIN`, `DATASET/TEST` 의 O/R 이미지를 클래스별로 전부 모읍니다(원본 분할은 무시).
2. MD5 해시로 내용이 같은 이미지를 제거합니다. 같은 클래스 안 중복은 1장만 남기고, O/R 양쪽에 있는 이미지는 라벨이 모호해 둘 다 제거합니다.
3. 클래스별로 섞어 70/15/15 로 나눕니다(stratified, seed 42).
4. `data/{train,val,test}/{O,R}` 로 복사합니다(`ImageFolder` 형식).

**2) 모델 입력 변환 — 학습/평가 시 `transforms` 로 매번 적용 (저장하지 않음)**

- `Resize((224, 224))` → `ToTensor()` → ImageNet 평균/표준편차 `Normalize`
- 원본 크기는 가로 51~1460, 세로 69~1500 으로 제각각이라 224x224 로 통일합니다.
- student 도 같은 변환을 써야 teacher 와 공정하게 비교됩니다.
- 데이터 증강(flip, 회전 등)은 아직 쓰지 않았습니다.

**3) 검사 결과**: 깨진 파일 0건. 이미지 모드는 RGB 24,705장, 팔레트(P) 372장이며 `ImageFolder` 가 RGB 로 변환해 불러오므로 문제 없습니다. 원본 TRAIN-TEST 사이 같은 이미지 285건을 발견해 제거했습니다(25,077 → 24,750장).

`python 6_preprocess_report.py` 를 실행하면 위 과정을 보여 주는 그림이 `results/preprocessing/` 에 만들어집니다.

## 폴더 / 파일 구성

```
1_data_split.py          원본 -> train/val/test 분할 (MD5 중복 제거, stratify, seed 42)
2_teacher_finetune.py    ResNet18 파인튜닝. 기본은 backbone freeze, --unfreeze 는 전체 학습
3_evaluate.py            evaluate_model(): Accuracy/Precision/Recall/F1/Confusion Matrix (모든 모델 공통)
4_run_eval.py            저장된 teacher 가중치를 test set 으로 평가
5_compare.py             freeze vs unfreeze 비교표/그래프 생성
6_preprocess_report.py   전처리 과정 그림(중복 제거, 크기 분포, 분할, 변환 예시) 생성
7_student_kd.ipynb       Student CNN(S/M) 구현, 지식 증류 학습, baseline vs KD 비교 평가 (결과: results/kd/)
results/                 결과 표와 그래프
teacher_history*.json    epoch 별 loss / acc / 학습 시간
```

## 실행 방법

환경: Python 3.11, PyTorch 2.11 (CUDA 12.8 빌드). RTX 50 시리즈(Blackwell)는 CUDA 12.8 이상 빌드가 필요합니다.

```bash
python -m venv venv
venv\Scripts\activate
pip install torch==2.11.0+cu128 torchvision --index-url https://download.pytorch.org/whl/cu128
pip install scikit-learn matplotlib pillow

python 1_data_split.py                       # data/{train,val,test}/{O,R} 생성 (Release 의 data_split.zip 을 풀었다면 생략)
python 2_teacher_finetune.py                 # freeze   -> teacher_resnet18.pth
python 2_teacher_finetune.py --unfreeze      # unfreeze -> teacher_resnet18_unfreeze.pth
python 4_run_eval.py                         # test 평가
python 5_compare.py                          # 비교표
```

모든 경로는 스크립트가 있는 폴더(저장소 루트) 기준 상대경로라서, 저장소를 어디에 받아도 그대로 동작합니다.
데이터(`data/` 또는 `DATASET/`)와 `.pth` 가중치 파일은 저장소에 포함하지 않았습니다. 실험 결과(`results/`)는 저장소에 포함되어 있고, 학습된 체크포인트(`checkpoints/`, `results/multiclass_kd*/ckpt/`)는 Releases 에서 받을 수 있습니다.

| 받을 것 | Release | 둘 곳 |
|---|---|---|
| 분할 데이터 `data_split.zip` | [`v0.2-data`](https://github.com/machoMAN4885/waste-classification-15team/releases/tag/v0.2-data) | 저장소 루트에서 압축 해제 -> `data/` |
| Teacher 가중치 `teacher_resnet18_unfreeze.pth` | [`v0.1-teacher`](https://github.com/machoMAN4885/waste-classification-15team/releases/tag/v0.1-teacher) | 저장소 루트 |
| Student 체크포인트 `checkpoints_student.zip` (140개) | [`v0.3-checkpoints`](https://github.com/machoMAN4885/waste-classification-15team/releases/tag/v0.3-checkpoints) | 저장소 루트에서 압축 해제 -> `checkpoints/` |
| Subclass teacher 체크포인트 `checkpoints_teacher.zip` (14개) | [`v0.3-checkpoints`](https://github.com/machoMAN4885/waste-classification-15team/releases/tag/v0.3-checkpoints) | 저장소 루트에서 압축 해제 -> `checkpoints/` |
| 다중분류 KD 체크포인트 `multiclass_kd_ckpt.zip` (21개) | [`v0.3-checkpoints`](https://github.com/machoMAN4885/waste-classification-15team/releases/tag/v0.3-checkpoints) | 저장소 루트에서 압축 해제 -> `results/multiclass_kd*/ckpt/` |

## Teacher 실험 결과

입력 224x224, ImageNet 정규화, batch 32, 15 epoch, Adam(lr=1e-4), 클래스 가중 손실로 두 버전의 조건을 동일하게 맞췄습니다.
test set(3,714장) 기준입니다.

| 모델 | Test Acc | Precision | Recall | F1 | 총 학습시간 |
|---|---|---|---|---|---|
| ResNet18 freeze (fc만 학습) | 92.62% | 0.906 | 0.932 | 0.919 | 634초 |
| ResNet18 unfreeze (전체 학습) | **95.37%** | 0.952 | 0.944 | 0.948 | 1,135초 (1.79배) |

- 전체를 학습(unfreeze)하면 정확도가 약 2.75%p 높아지고 학습 시간은 약 1.8배 늘어납니다.
- unfreeze 는 train 정확도가 99% 대인데 val 은 95% 대라서 과적합 경향이 있습니다.
- 시드를 고정하지 않아서 재실행하면 소수점 둘째 자리 정도 달라질 수 있습니다.
- 상세 표와 그래프는 `results/` 를 참고하세요.

## Student / 지식 증류 실험 결과

`7_student_kd.ipynb` 에서 실행합니다. `data/` 와 `teacher_resnet18_unfreeze.pth` 가 저장소 루트에 있어야 하고,
추가로 `pip install pandas scipy jupyter` 가 필요합니다. RTX 5080 기준 전체 실행에 약 30분 걸립니다(`SEEDS = [42]` 로 줄이면 약 10분).

- Student: `Conv3x3-BN-ReLU-MaxPool` 블록 4개 + GAP + Linear. S 는 채널 16-32-64-128, M 은 32-64-128-256 입니다.
- KD: teacher(ResNet18 unfreeze)의 logit 을 temperature 4 로 부드럽게 만들어 모방(비중 0.7) + 정답 CE(비중 0.3).
- 공통 조건: 입력 224x224, batch 32, 15 epoch, Adam(lr=1e-3, cosine), 클래스 가중 손실, 좌우 반전 증강.
  baseline 과 KD 는 초기 가중치와 배치 순서까지 같고 손실만 다릅니다.
- 시드 3개(42, 43, 44)로 반복한 test set(3,714장) 평균 ± 표준편차입니다.

| 모델 | 파라미터 | Test Acc | F1 | MCC | ROC-AUC | Log loss | ECE |
|---|---|---|---|---|---|---|---|
| Teacher ResNet18 | 11,177,538 | 0.9537 | 0.9482 | 0.9063 | 0.9872 | — | — |
| Student-S baseline | 97,938 | 0.8987 ± 0.0003 | 0.8893 | 0.7965 | 0.9570 | 0.2667 | 0.0154 |
| Student-S KD | 97,938 | 0.9018 ± 0.0009 | 0.8910 | 0.8017 | 0.9572 | 0.4383 | 0.0664 |
| Student-M baseline | 389,410 | 0.9067 ± 0.0013 | 0.8978 | 0.8125 | 0.9604 | 0.2556 | 0.0162 |
| Student-M KD | 389,410 | 0.9049 ± 0.0013 | 0.8947 | 0.8080 | 0.9603 | 0.4211 | 0.0641 |

- **이 설정에서는 지식 증류의 효과가 뚜렷하지 않았습니다.** Student-S 는 KD 가 정확도 +0.31%p(3개 시드 모두 상승),
  Student-M 은 -0.18%p 였고, McNemar 검정에서는 6번 비교 모두 유의하지 않았습니다(p > 0.05).
- KD student 는 확률이 덜 정확합니다(log loss, ECE 가 나빠짐). 부드러운 teacher 분포를 따라 배워 확신도가 낮게 나오기 때문입니다.
- Student 는 teacher 보다 약 5%p 낮지만 훨씬 가볍습니다. S 는 파라미터 1/114, 연산량 1/9.3, CPU 추론 3.7배 빠름(2.1ms vs 7.8ms/장),
  M 은 파라미터 1/29, 연산량 1/2.5, CPU 추론 1.8배 빠름.
- 15 epoch 시점에 train 정확도가 약 90% 로 아직 오르는 중이라 student 가 덜 학습된 상태입니다.
- 지표별 표(Precision/Recall/Specificity/PR-AUC/Brier/teacher 일치율 등), 혼동행렬, ROC/PR 곡선, 학습곡선은 노트북과 `results/kd/` 에 있습니다.

## KD 실패 원인 분석 및 재실험 (후속)

위 결과(KD 효과 없음)는 실패한 실험 기록으로 그대로 두고, `7_student_kd.ipynb` 의 **9장**에 원인 분석과 재실험을 덧붙였습니다.
1~8장 셀과 `results/kd/` 는 수정하지 않았고, 새 결과는 `results/kd_v2/` 에 있습니다.
재실험은 Student-S, 시드 42 하나로만 했고 Apple M5(MPS)에서 실행했습니다(baseline 도 같은 환경에서 다시 학습).

**원인**

- Teacher 가 train 을 외웠습니다(train 정확도 99.8%, 라벨과 다른 예측 31장). soft target 이 사실상 정답 라벨입니다.
- 2클래스라 logit 증류가 전달하는 정보가 샘플당 숫자 1개뿐입니다.
- `T=4` 는 정확도를 바꾸지 않고 student 를 **과신**하게 만들었습니다(T 1→2→4 에서 ECE 0.014→0.052→0.066, 정확도는 동일).
  위 절의 "확신도가 낮게 나오기 때문"이라는 설명은 반대였습니다.
- 라벨 데이터가 충분해 student 가 과적합하지 않았고(train 90.1% / val 89.5%), KD 가 줄 이득이 없었습니다.

**재실험 결과** (test 3,714장, Δ 와 McNemar p 는 같은 데이터 조건의 baseline 대비)

| 조건 | 실행 | Test Acc | Δ | p |
|---|---|---|---|---|
| 전체 데이터, 15 epoch | baseline | 0.8971 | — | — |
| | logit KD T=4 (실패한 설정 재현) | 0.8993 | +0.22%p | 0.54 |
| | 특징 증류 | 0.9009 | +0.38%p | 0.19 |
| | mixup 증류 | 0.8926 | −0.46%p | 0.19 |
| | subclass 증류 (LELP) | 0.9015 | +0.43%p | 0.17 |
| 라벨 10%, 60 epoch | baseline | 0.8807 | — | — |
| | logit KD (같은 이미지) | 0.8826 | +0.19%p | 0.61 |
| | subclass 증류 (같은 이미지) | 0.8845 | +0.38%p | 0.27 |
| | logit KD + 라벨 없는 90% | 0.8950 | **+1.43%p** | **3e-5** |
| | subclass 증류 + 라벨 없는 90% | 0.9006 | **+1.99%p** | **6e-8** |

- 전체 데이터 조건에서는 어떤 증류 방식도 유의한 차이를 만들지 못했습니다.
- KD 가 유의하게 이긴 것은 **라벨이 적고, teacher 가 라벨 없는 이미지에 답을 줄 때**뿐입니다.
  이때 라벨 10% 만으로 전체 라벨 baseline(0.8971)과 같은 수준(0.9006, p=0.32)이 됩니다.
  다만 이 두 실행은 baseline 보다 많은 이미지를 봤으므로, 이득은 soft label 자체보다 teacher 가 라벨 없는 데이터를 쓸 수 있게 해 준 효과입니다.
- 시드 1개 결과이므로 0.5%p 미만의 차이는 해석하지 않습니다. 문헌 조사와 가설별 판정은 노트북 9-8, 9-10 에 있습니다.

## Baseline subclass 분포 대조군 (12번, A20)

`9_subclass_kd.ipynb` 15-4 한계 1(20출력 구조 효과를 분리하지 못함)을 풀기 위해
`12_baseline_subclass.ipynb` 에서 **A20** 을 새로 학습했습니다.

- A20 = Student-S 20출력, **정답 class CE만**, teacher 없음, D5k 5,000, 24,000 step, seeds 1–5 (clean 조건과 동일).
- 비교: `A`(2출력 baseline) / `A20`(20출력, 정답만) / `C`(subclass KD, 20출력).
- 결과(5 seeds, test 3,714장): A 90.10, A20 90.67(+0.57%p, p=.103, ns), C 90.96(+0.29%p vs A20, p=.101, ns; C−A +0.86%p, p=.044).
- 분포: fidelity A20 9.0%, C 60.0%(무작위 5%) · KL(teacher‖model) A20 5.63, C 0.70.
- 해석: **20출력 head만으로는 정확도가 유의하게 오르지 않고 teacher 분포도 따라가지 못합니다.**
  A20−A(구조)와 C−A20(KD)는 모두 유의하지 않고, C−A 전체만 유의합니다. 정확도만으로는 구조/KD를 분리하기 어렵고, KD의 고유 이점은 분포 모방에서 분명합니다.
- 한계: A20은 full D5k에서만 학습해, 라벨 부족 N별로 head 효과를 분리하지 않았습니다.

## 앞으로 할 일
- **데이터 부족 실험** (`8_kd_data_scarcity.ipynb`): 학습 데이터가 줄어들 때 baseline 과 KD 모델의 성능이 각각 얼마나 떨어지는지 비교
  - 축 1 데이터셋 부족: 이미지와 라벨을 함께 250 ~ 4,000장으로 줄이고 같은 조건에서 teacher 유무만 바꿈
  - 축 2 라벨 부족: 이미지 4,000장은 두고 라벨만 250 ~ 2,000장으로 줄임. KD 모델은 라벨 없는 이미지에 teacher 의 답을 받음
- 직접 촬영한 사진으로 일반화 성능 확인, 데모 프로그램 제작
