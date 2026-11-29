"""
[A 역할 ②] Teacher 모델 만들기 (ResNet18 전이학습/파인튜닝)
================================================================
목적: 사전학습된 ResNet18을 가져와서 우리 데이터(유기성 vs 재활용)에
      맞게 파인튜닝해서 "teacher 모델"을 만든다.
      -> 이 teacher가 B(류동우)가 만들 student 모델에게
         지식 증류(Knowledge Distillation)로 지식을 전달하는 역할을 함.

수업 연결: ch11 (사전 학습 모델 활용하기)
  - 11.2 사전학습 모델 / 11.3 파인튜닝·전이학습 / 11.6~11.9 ResNet-18
  - "마지막 층만 교체" + "앞 층 고정(freeze)" 개념을 그대로 적용

학습 루프 구조는 수업에서 배운 공통 뼈대와 동일:
  예측(forward) -> 손실 계산(loss) -> 역전파(backward) -> 파라미터 수정(step)
"""

import json
import sys
import time
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

# ----------------------------------------------------------------------
# 0. 기본 설정
# ----------------------------------------------------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# 주의: 데이터가 2만 장 이상이라 학교 PC(NVIDIA GPU, CUDA 12.6)에서 돌리는 걸 추천
#       노트북(Intel Arc, CUDA 미지원)에서는 CPU라 매우 느릴 수 있음

NUM_CLASSES = 2          # Organic / Recyclable
BATCH_SIZE = 32
NUM_EPOCHS = 15          # 일단 15로 시작, 학습곡선 보고 조정
LR = 1e-4
ROOT = Path(__file__).resolve().parent   # 이 스크립트가 있는 폴더 기준 (어느 PC든 동일)
DATA_DIR = str(ROOT / "data")   # 1_data_split.py 결과물 (train/val/test 폴더)
# 실행: python 2_teacher_finetune.py            -> backbone freeze (fc만 학습, ch11 기본)
#       python 2_teacher_finetune.py --unfreeze -> 전체 파라미터 학습 (비교 실험용)
# 나머지 조건(batch/epoch/lr/증강/가중손실)은 동일하게 유지해야 공정 비교가 됨
UNFREEZE = "--unfreeze" in sys.argv
SUFFIX = "_unfreeze" if UNFREEZE else ""
SAVE_PATH = str(ROOT / f"teacher_resnet18{SUFFIX}.pth")
HISTORY_PATH = str(ROOT / f"teacher_history{SUFFIX}.json")


def build_dataloaders():
    """
    ImageFolder로 train/val 데이터를 불러온다. (ch12 방식)
    ResNet18이 ImageNet으로 학습될 때 쓰인 통계(mean/std)로 정규화해야
    pretrained 가중치의 성능이 제대로 나옴 (ch11에서 강조하는 부분).
    """
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],   # ImageNet 표준 평균
        std=[0.229, 0.224, 0.225],    # ImageNet 표준 표준편차
    )

    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),   # ResNet18 입력 크기에 맞춤
        transforms.ToTensor(),
        normalize,
    ])
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        normalize,
    ])

    train_set = datasets.ImageFolder(f"{DATA_DIR}/train", transform=train_transform)
    val_set = datasets.ImageFolder(f"{DATA_DIR}/val", transform=val_transform)

    print(f"클래스 매핑: {train_set.class_to_idx}")  # {'O': 0, 'R': 1} 식으로 확인

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False)
    return train_loader, val_loader, train_set


def build_teacher_model():
    """
    ResNet18을 가져와서:
      1) 앞부분(합성곱 레이어들)은 일단 고정(freeze) -> ImageNet에서 배운
         일반적인 특징 추출 능력을 그대로 활용
      2) 마지막 FC(완전연결) 층만 우리 클래스 수(2개)에 맞게 교체해서 학습
    (ch11: "앞 층 = 일반 특징, 뒤 층 = 과제 특화" 원리를 그대로 적용)
    """
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

    # 1) 전체 파라미터 고정 (--unfreeze 이면 고정하지 않고 전체를 학습)
    if not UNFREEZE:
        for param in model.parameters():
            param.requires_grad = False

    # 2) 마지막 층 교체 (이 층만 requires_grad=True 상태로 새로 생성됨)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)

    return model.to(DEVICE)


def train_one_epoch(model, loader, optimizer, criterion):
    """한 epoch 학습: 예측 -> 손실 -> 역전파 -> 파라미터 수정"""
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)              # 예측
        loss = criterion(outputs, labels)    # 손실 계산
        loss.backward()                      # 역전파 (기울기 계산)
        optimizer.step()                     # 파라미터 수정

        total_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += images.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion):
    """검증 데이터로 성능 확인 (파라미터 수정 없음, 평가만)"""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        outputs = model(images)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += images.size(0)

    return total_loss / total, correct / total


def main():
    train_loader, val_loader, train_set = build_dataloaders()
    model = build_teacher_model()

    # 클래스 불균형 보정: 샘플 수에 반비례하는 가중치 (적은 클래스일수록 큼)
    counts = torch.bincount(torch.tensor(train_set.targets), minlength=NUM_CLASSES).float()
    class_weights = (counts.sum() / (NUM_CLASSES * counts)).to(DEVICE)
    print(f"클래스별 개수: {counts.tolist()} -> loss 가중치: {class_weights.tolist()}")
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    # 고정 안 된 파라미터(=새로 바꾼 fc층)만 optimizer에 전달
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=LR
    )

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "epoch_time_sec": []}
    best_val_acc = 0.0

    for epoch in range(1, NUM_EPOCHS + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion)
        val_loss, val_acc = evaluate(model, val_loader, criterion)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["epoch_time_sec"].append(round(time.time() - t0, 2))

        print(f"[Epoch {epoch}/{NUM_EPOCHS}] "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | "
              f"time={history['epoch_time_sec'][-1]:.1f}s")

        # val 정확도가 가장 높은 epoch의 가중치를 저장 (test는 건드리지 않음)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), SAVE_PATH)

    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"\nTeacher 모델 저장 완료 (best val_acc={best_val_acc:.4f}): {SAVE_PATH}")
    print("-> 이 파일을 B(류동우)에게 공유하면 지식 증류 학습에 바로 쓸 수 있음")

    return history


if __name__ == "__main__":
    main()
