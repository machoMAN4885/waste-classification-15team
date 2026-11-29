"""
[A 역할 ③] 평가지표 작성 (표/그래프로 정리)
================================================
목적: 학습된 모델(teacher든, student든, KD-student든 전부 같은 방식으로)을
      test 데이터로 평가해서, "모델이 합리적임을 입증"하는 근거 자료를 만든다.

출력물:
  - results_table.csv   : 모델별 Accuracy/Precision/Recall/F1 비교표
  - confusion_matrix.png: 어떤 클래스를 헷갈리는지 보여주는 그림
  - history_curve.png   : train/val 학습곡선 (teacher_finetune.py의 history 사용)

사용법:
  이 파일의 evaluate_model() 함수를, teacher / student / KD-student
  각 모델에 대해 한 번씩 호출하고 결과를 results_table.csv에 누적하면 됨.
  (류동우님 student 모델도 이 함수 그대로 재사용 가능 -> 평가 기준 통일)
"""

import csv
import torch
from pathlib import Path
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)
import matplotlib.pyplot as plt

RESULTS_CSV = Path("results_table.csv")


@torch.no_grad()
def collect_predictions(model, loader, device):
    """test 데이터 전체에 대해 모델 예측값과 정답을 모은다."""
    model.eval()
    all_preds, all_labels = [], []

    for images, labels in loader:
        images = images.to(device)
        outputs = model(images)
        preds = outputs.argmax(1).cpu()

        all_preds.extend(preds.tolist())
        all_labels.extend(labels.tolist())

    return all_labels, all_preds


def evaluate_model(model, test_loader, device, model_name: str):
    """
    핵심 평가 함수.
    model_name 예시: "Teacher(ResNet18)", "Student(일반학습)", "Student(KD)"
    -> 이름만 다르게 넣어서 여러 번 호출하면 results_table.csv에 한 줄씩 쌓임
    """
    y_true, y_pred = collect_predictions(model, test_loader, device)

    acc = accuracy_score(y_true, y_pred)
    # average="binary"는 2클래스일 때. pos_label은 상황 보고 조정 (예: R=1을 양성으로)
    precision = precision_score(y_true, y_pred, average="binary")
    recall = recall_score(y_true, y_pred, average="binary")
    f1 = f1_score(y_true, y_pred, average="binary")
    cm = confusion_matrix(y_true, y_pred)

    print(f"\n=== {model_name} 평가 결과 ===")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print(f"Confusion Matrix:\n{cm}")

    # 표(csv)에 한 줄 추가 (팀원들과 공유할 때 엑셀로 바로 열어볼 수 있음)
    file_exists = RESULTS_CSV.exists()
    with open(RESULTS_CSV, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["model_name", "accuracy", "precision", "recall", "f1"])
        writer.writerow([model_name, acc, precision, recall, f1])

    # confusion matrix 그림으로 저장 (모델 이름별로 파일 따로)
    plt.figure()
    plt.imshow(cm, cmap="Blues")
    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")
    plt.colorbar()
    safe_name = model_name.replace(" ", "_").replace("(", "").replace(")", "")
    plt.savefig(f"confusion_matrix_{safe_name}.png")
    plt.close()

    return {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1}


def plot_training_history(history: dict, model_name: str):
    """
    teacher_finetune.py (또는 student 학습 코드)에서 나온 history 딕셔너리로
    학습 곡선을 그린다. (ch10 스타일: train/val 곡선 같이 그려서 과적합 확인)
    """
    epochs = range(1, len(history["train_acc"]) + 1)

    plt.figure()
    plt.plot(epochs, history["train_acc"], label="train_acc")
    plt.plot(epochs, history["val_acc"], label="val_acc")
    plt.title(f"Accuracy Curve - {model_name}")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.savefig(f"history_curve_{model_name}.png")
    plt.close()


if __name__ == "__main__":
    print("이 파일은 직접 실행하는 게 아니라, teacher/student 학습 스크립트에서")
    print("evaluate_model()과 plot_training_history()를 import해서 쓰는 용도입니다.")
    print("예: from evaluate import evaluate_model, plot_training_history")
