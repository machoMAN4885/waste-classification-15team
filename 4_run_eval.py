"""
[A 역할 ③-실행] 저장된 teacher 가중치들을 test set으로 평가하고 표/그래프를 만든다.
3_evaluate.py 는 파일명이 숫자로 시작해 import 할 수 없으므로 importlib 로 불러온다.

사용: python 4_run_eval.py
  - freeze  : teacher_resnet18.pth          (+ teacher_history.json)
  - unfreeze: teacher_resnet18_unfreeze.pth (+ teacher_history_unfreeze.json)
  있는 것만 평가한다. 결과는 results_table.csv(누적)와 PNG로 저장.
"""

import importlib.util
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 32

spec = importlib.util.spec_from_file_location("evaluate3", ROOT / "3_evaluate.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)
# 산출물이 실행 위치와 상관없이 <프로젝트>/results 에 모이도록 고정
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
ev.RESULTS_CSV = OUT / "results_table.csv"

RUNS = [
    ("Teacher-ResNet18-freeze", ROOT / "teacher_resnet18.pth", ROOT / "teacher_history.json"),
    ("Teacher-ResNet18-unfreeze", ROOT / "teacher_resnet18_unfreeze.pth", ROOT / "teacher_history_unfreeze.json"),
]


def build_test_loader():
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    ds = datasets.ImageFolder(DATA_DIR / "test", transform=tf)
    print("test 클래스 매핑:", ds.class_to_idx, "| 이미지 수:", len(ds))
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)


def load_teacher(path):
    m = models.resnet18()
    m.fc = nn.Linear(m.fc.in_features, 2)
    m.load_state_dict(torch.load(path, map_location=DEVICE))
    return m.to(DEVICE)


def main():
    import os
    os.chdir(OUT)  # evaluate_model 이 상대경로로 PNG 를 저장하므로
    loader = build_test_loader()
    if ev.RESULTS_CSV.exists():
        ev.RESULTS_CSV.unlink()  # 재실행 시 중복 행 방지

    for name, weights, hist in RUNS:
        if not weights.exists():
            print(f"[건너뜀] {name}: {weights.name} 없음")
            continue
        ev.evaluate_model(load_teacher(weights), loader, DEVICE, name)
        if hist.exists():
            ev.plot_training_history(json.loads(hist.read_text(encoding="utf-8")), name)

    print(f"\n결과 폴더: {OUT}")


if __name__ == "__main__":
    main()
