# -*- coding: utf-8 -*-
"""로컬 데모 웹: 사진 업로드/선택 → teacher / student KD / baseline A20의 답·subclass 분포.

학습 없음. 저장된 체크포인트만 로드:
  teacher  = checkpoints/kdsub_T_sub_S10_b10_d5000.pth   (ResNet18, 출력 20)
  student  = checkpoints/kdsub_student_C_seed1.pth       (Student-S subclass 증류, 출력 20)
  baseline = checkpoints/kdsub_student_A20_seed1.pth     (Student-S 20출력, 정답만, teacher 없음)
테스트 이미지 = 학습에 쓰이지 않은 test split(held-out) + 사용자 업로드.

실행:  venv\\Scripts\\python.exe web\\app.py   →  http://127.0.0.1:5000
"""
import io
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from PIL import Image
from flask import Flask, render_template, request, jsonify, send_file

ROOT = Path(__file__).resolve().parent.parent
CKPT = ROOT / "checkpoints"
CACHE = ROOT / "data" / "cache"
NUM_CLASSES, S = 2, 10
CLASS_NAMES = ["O (유기성)", "R (재활용)"]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MEAN, STD = MEAN.to(DEVICE), STD.to(DEVICE)
GALLERY_N = 24


class StudentCNN(nn.Module):
    def __init__(self, channels=(16, 32, 64, 128), num_out=NUM_CLASSES * S, dropout=0.3):
        super().__init__()
        layers, in_ch = [], 3
        for out_ch in channels:
            layers += [nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch),
                       nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            in_ch = out_ch
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                        nn.Dropout(dropout), nn.Linear(in_ch, num_out))

    def forward(self, x):
        return self.classifier(self.features(x))


def load_models():
    t = models.resnet18(weights=None)
    t.fc = nn.Linear(t.fc.in_features, NUM_CLASSES * S)
    t.load_state_dict(torch.load(CKPT / "kdsub_T_sub_S10_b10_d5000.pth", map_location=DEVICE))
    s = StudentCNN()
    s.load_state_dict(torch.load(CKPT / "kdsub_student_C_seed1.pth", map_location=DEVICE))
    b = StudentCNN()
    b.load_state_dict(torch.load(CKPT / "kdsub_student_A20_seed1.pth", map_location=DEVICE))
    return t.to(DEVICE).eval(), s.to(DEVICE).eval(), b.to(DEVICE).eval()


TEACHER, STUDENT, BASELINE = load_models()
_test_x = np.load(CACHE / "test_224.npy", mmap_mode="r")
_test_y = np.load(CACHE / "test_labels.npy")
GALLERY_IDX = np.linspace(0, len(_test_x) - 1, GALLERY_N).astype(int).tolist()

app = Flask(__name__)


def to_input(uint8_hwc):
    x = torch.from_numpy(np.ascontiguousarray(uint8_hwc)).permute(2, 0, 1).unsqueeze(0).to(DEVICE).float().div_(255)
    return (x - MEAN) / STD


def dist(z):
    """logit (1,20) -> class 확률(2) + subclass 확률(20)."""
    p = F.softmax(z[0], dim=0).double().cpu().numpy()
    sub = p / p.sum()
    cls = sub.reshape(NUM_CLASSES, S).sum(1)
    cls = cls / cls.sum()
    label = int(cls.argmax())
    return {"label": label, "name": CLASS_NAMES[label], "conf": float(cls[label]),
            "class_probs": [float(v) for v in cls], "subclass_probs": [float(v) for v in sub]}


@torch.no_grad()
def predict(uint8_hwc):
    x = to_input(uint8_hwc)
    # baseline A20 = 20출력 head, 정답만 학습. subclass 분포를 측정할 수 있다.
    return {"teacher": dist(TEACHER(x)), "student": dist(STUDENT(x)), "baseline": dist(BASELINE(x))}


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/gallery")
def gallery():
    return jsonify([{"id": int(i), "true": int(_test_y[i])} for i in GALLERY_IDX])


@app.get("/img/test/<int:i>")
def test_img(i):
    if not 0 <= i < len(_test_x):
        return jsonify(error="bad index"), 404
    buf = io.BytesIO()
    Image.fromarray(np.asarray(_test_x[i]).transpose(1, 2, 0)).save(buf, format="PNG")
    buf.seek(0)
    return send_file(buf, mimetype="image/png")


@app.get("/api/predict/test/<int:i>")
def predict_test(i):
    if not 0 <= i < len(_test_x):
        return jsonify(error="bad index"), 404
    out = predict(np.asarray(_test_x[i]).transpose(1, 2, 0))
    out.update(source=f"test #{i} (held-out)", true=int(_test_y[i]))
    out["agree"] = out["teacher"]["label"] == out["student"]["label"]
    return jsonify(out)


@app.post("/api/predict")
def predict_upload():
    f = request.files.get("file")
    if f is None:
        return jsonify(error="no file"), 400
    img = Image.open(f.stream).convert("RGB").resize((224, 224))
    out = predict(np.asarray(img, dtype=np.uint8))
    out.update(source="업로드 사진 (학습에 사용된 적 없음)", true=None)
    out["agree"] = out["teacher"]["label"] == out["student"]["label"]
    return jsonify(out)


if __name__ == "__main__":
    print(f"device={DEVICE} | gallery={len(GALLERY_IDX)} held-out test images")
    app.run(host="127.0.0.1", port=5000, debug=False)
