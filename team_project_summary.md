# 컴퓨터비전응용 팀플 - 진행상황 요약 (터미널 Claude Code 브리핑용)

## 과제 기본 정보
- 수업: 컴퓨터비전응용, 15조 (팀원: 류동우, 이새열)
- 목표: 사용자 정의 데이터로 이미지 **이진 분류** 소프트웨어 제작 (로컬 웹앱/프로그램, 서버 불필요)
- 평가 20점: 완성도10(기획2,UI2,데모정확도2,Github/README2,발표/PPT2)
- 필수: Github 레포, README, 최종발표 때 "처음 보는 영상"으로 즉석 데모
- 일정: 13주(11/30) 기획서+구현, 14주(12/7) 구현, 15주(12/14) 최종발표(14:00 시작)

## 주제 변천사
1. (초기 후보) 눈 뜸/감음 졸음운전 감지 → 타 팀이 거의 동일 주제 선점, 포기
2. (중간 후보) 안경 착용 판별 → 타 팀이 먼저 함
3. **최종 확정: 유기성 쓰레기(Organic) vs 재활용 쓰레기(Recyclable) 이진 분류**

## 데이터셋
- Kaggle `techsash/waste-classification-data` (Organic/Recyclable 2클래스, 2만 장 이상)
- 폴더 구조: `archive 1/DATASET/TRAIN/{O,R}/`, `archive 1/DATASET/TEST/{O,R}/`
- 여기에 각자 직접 촬영한 사진(30~40장, 데모 일반화 검증용)을 보강 예정
- ⚠️ 클라우드 환경에서는 Kaggle 접속이 네트워크 정책상 차단되어 직접 다운로드 불가 → 사람이 직접 받아서 로컬(C:\CV)에 배치해야 함

## 방법론: 지식 증류 (Knowledge Distillation)
- **Teacher**: ResNet18 (ImageNet pretrained) → 우리 데이터로 파인튜닝
- **Student**: 전공책(ch09) 스타일의 간단한 CNN (baseline)
- 비교 대상: 일반 student 학습 vs KD로 학습한 student
- 수업 연계: ch10(튜닝기법: dropout/batchnorm/augmentation), ch11(사전학습모델 ResNet18, 파인튜닝, freeze), ch12(ImageFolder 커스텀 데이터)
- "모델이 합리적임을 입증": baseline CNN vs ResNet18 전이학습 비교표(Accuracy/Precision/Recall/F1/Confusion Matrix)를 공정한 조건(같은 입력크기/batch/epoch)으로 제시

## 역할 분담
**A (이새열, 본인)**
1. 데이터 정리·분할 (train/val/test = 70/15/15, stratify)
2. Teacher 모델(ResNet18) 파인튜닝
3. 평가지표 작성 (표/그래프)

**B (류동우)**
1. Student 모델 구현 (전공책 참고)
2. 지식 증류 학습 구현
3. 일반 student vs KD-student 비교

## 작성된 코드 (A 역할, 로컬 폴더에 배치 예정)
| 파일 | 역할 |
|---|---|
| `1_data_split.py` | 원본 데이터 → train/val/test 분할 (ImageFolder 형식 출력) |
| `2_teacher_finetune.py` | ResNet18 전이학습/파인튜닝으로 teacher 모델 생성, `teacher_resnet18.pth` 저장 |
| `3_evaluate.py` | Accuracy/Precision/Recall/F1/Confusion Matrix 계산, teacher/student/KD-student 공통 평가 함수 (`evaluate_model()`) |

- 세 파일 모두 문법 검증만 마쳤고, 실제 데이터로는 아직 실행 못 해봄 (데이터가 클라우드 환경에 없었음)
- `2_teacher_finetune.py`는 입력 224×224, ImageNet 정규화, `requires_grad=False`로 백본 고정 + fc층만 교체하는 ch11 방식
- `3_evaluate.py`의 `evaluate_model(model, test_loader, device, model_name)`을 teacher/student/KD-student에 전부 동일하게 적용해야 공정 비교가 됨

## 다음 할 일 (터미널에서 이어서)
1. `archive 1/DATASET` 실제 폴더 구조가 위 가정(TRAIN/TEST 아래 O/R)과 맞는지 확인
2. `1_data_split.py`의 `RAW_DIR` 경로를 실제 데이터 위치에 맞게 조정 후 실행
3. `2_teacher_finetune.py` 돌려서 baseline 결과 확인 (학교 PC GPU, CUDA 12.6 사용)
4. 결과 보고 `3_evaluate.py`로 표/그래프 생성
5. `teacher_resnet18.pth`를 류동우님께 전달해서 KD 학습 연결
6. Github 레포 세팅 + README 작성

## 환경 메모
- 학교 PC: NVIDIA GPU, CUDA 12.6, Python 3.12.5, `C:\CV`에 venv
- 노트북: Intel Arc 140V (CUDA 미지원, CPU만 가능) → 무거운 학습은 학교 PC 권장
