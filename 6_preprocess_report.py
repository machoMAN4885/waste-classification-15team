"""
데이터 전처리 과정 리포트 (발표/README용 그림 생성)
  results/preprocessing/ 아래에 PNG 와 summary.md 를 만든다.

  1) 원본 현황: 클래스별/원본분할별 개수, 깨진 파일/이미지 모드 검사
  2) 중복 제거: 같은 내용(MD5) 이미지 수, TRAIN-TEST 누수 건수
  3) 이미지 크기 분포 (리사이즈가 필요한 이유)
  4) 분할 결과 (train/val/test x O/R)
  5) 입력 변환 예시: 원본 -> 224x224 리사이즈 -> ImageNet 정규화
필요: DATASET/ (원본), data/ (1_data_split.py 실행 결과)
"""
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parent
RAW, DATA = ROOT / "DATASET", ROOT / "data"
OUT = ROOT / "results" / "preprocessing"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams["font.family"] = ["Malgun Gothic", "AppleGothic", "NanumGothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
CLASSES = ["O", "R"]
NAMES = {"O": "Organic(O)", "R": "Recyclable(R)"}

# ---- 원본 스캔: 개수, 이미지 모드/크기, 깨진 파일, MD5 -----------------------
files = defaultdict(list)  # (원본분할, 클래스) -> [path]
for split in ("TRAIN", "TEST"):
    for c in CLASSES:
        files[(split, c)] = sorted((RAW / split / c).glob("*.jpg"))

modes, sizes, broken = Counter(), [], []
md5_of = {}
for (split, c), paths in files.items():
    for p in paths:
        md5_of[p] = hashlib.md5(p.read_bytes()).hexdigest()
        try:
            with Image.open(p) as im:
                im.verify()
            with Image.open(p) as im:
                modes[im.mode] += 1
                sizes.append((im.width, im.height, c))
        except Exception:
            broken.append(p.name)

n_raw = {k: len(v) for k, v in files.items()}
total_raw = sum(n_raw.values())

# ---- 중복 분석 ---------------------------------------------------------------
hash_paths = defaultdict(list)
for p, h in md5_of.items():
    hash_paths[h].append(p)
dup_groups = {h: ps for h, ps in hash_paths.items() if len(ps) > 1}
extra_copies = sum(len(ps) - 1 for ps in dup_groups.values())
train_h = {md5_of[p] for (s, c), ps in files.items() if s == "TRAIN" for p in ps}
test_h = {md5_of[p] for (s, c), ps in files.items() if s == "TEST" for p in ps}
leak = len(train_h & test_h)
cross_cls = sum(1 for ps in dup_groups.values() if len({p.parent.name for p in ps}) > 1)
total_after = len(hash_paths) - cross_cls  # 서로 다른 클래스에 걸친 중복은 양쪽 모두 제거

# ---- 그림 1: 원본 현황 + 중복 제거 전후 --------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
x = np.arange(2)
ax[0].bar(x - 0.2, [n_raw[("TRAIN", c)] for c in CLASSES], 0.4, label="TRAIN")
ax[0].bar(x + 0.2, [n_raw[("TEST", c)] for c in CLASSES], 0.4, label="TEST")
ax[0].set_xticks(x, [NAMES[c] for c in CLASSES]); ax[0].set_title("원본 이미지 수 (Kaggle 기본 분할)")
for i, c in enumerate(CLASSES):
    ax[0].text(i - 0.2, n_raw[("TRAIN", c)], n_raw[("TRAIN", c)], ha="center", va="bottom")
    ax[0].text(i + 0.2, n_raw[("TEST", c)], n_raw[("TEST", c)], ha="center", va="bottom")
ax[0].legend()
ax[1].bar(["중복 제거 전", "중복 제거 후"], [total_raw, total_after], color=["#999", "#2a7"])
for i, v in enumerate([total_raw, total_after]):
    ax[1].text(i, v, f"{v:,}", ha="center", va="bottom")
ax[1].set_title(f"중복 제거 (TRAIN-TEST 겹침 {leak}건)")
fig.tight_layout(); fig.savefig(OUT / "1_raw_and_dedup.png", dpi=130); plt.close(fig)

# ---- 그림 2: 이미지 크기 분포 -------------------------------------------------
w = np.array([s[0] for s in sizes]); h = np.array([s[1] for s in sizes])
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].scatter(w, h, s=2, alpha=0.2)
ax[0].set_xlabel("width"); ax[0].set_ylabel("height"); ax[0].set_title("원본 이미지 크기 (제각각)")
ax[1].hist(w / h, bins=50)
ax[1].set_xlabel("가로/세로 비율"); ax[1].set_title("종횡비 분포 -> 224x224 로 통일")
fig.tight_layout(); fig.savefig(OUT / "2_image_sizes.png", dpi=130); plt.close(fig)

# ---- 그림 3: 분할 결과 -------------------------------------------------------
split_n = {(s, c): len(list((DATA / s / c).glob("*.jpg"))) for s in ("train", "val", "test") for c in CLASSES}
fig, ax = plt.subplots(figsize=(6.5, 4))
x = np.arange(3)
for j, c in enumerate(CLASSES):
    vals = [split_n[(s, c)] for s in ("train", "val", "test")]
    ax.bar(x + (j - 0.5) * 0.4, vals, 0.4, label=NAMES[c])
    for i, v in enumerate(vals):
        ax.text(i + (j - 0.5) * 0.4, v, v, ha="center", va="bottom")
ax.set_xticks(x, ["train 70%", "val 15%", "test 15%"]); ax.legend(); ax.set_title("최종 분할 (stratified, seed 42)")
fig.tight_layout(); fig.savefig(OUT / "3_split.png", dpi=130); plt.close(fig)

# ---- 그림 4: 입력 변환 예시 (원본 -> 리사이즈 -> 정규화) ---------------------
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
to_t = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                           transforms.Normalize(MEAN.tolist(), STD.tolist())])
samples = [sorted((DATA / "train" / c).glob("*.jpg"))[i] for c in CLASSES for i in (0, 1)]
fig, ax = plt.subplots(3, len(samples), figsize=(3 * len(samples), 9))
for j, p in enumerate(samples):
    im = Image.open(p).convert("RGB")
    t = to_t(im)
    vis = (t.numpy().transpose(1, 2, 0) * STD + MEAN).clip(0, 1)  # 정규화 확인용 복원
    ax[0, j].imshow(im); ax[0, j].set_title(f"{NAMES[p.parent.name]}\n원본 {im.width}x{im.height}")
    ax[1, j].imshow(im.resize((224, 224))); ax[1, j].set_title("Resize 224x224")
    ax[2, j].imshow(vis); ax[2, j].set_title(f"Normalize 적용 (보기용 복원)\n텐서 값범위 [{t.min():.2f}, {t.max():.2f}]")
    for r in range(3):
        ax[r, j].axis("off")
fig.tight_layout(); fig.savefig(OUT / "4_transform_examples.png", dpi=110); plt.close(fig)

# ---- 요약 ---------------------------------------------------------------------
md = [
    "# 데이터 전처리 요약", "",
    f"- 원본: {total_raw:,}장 (TRAIN {sum(v for (s,_),v in n_raw.items() if s=='TRAIN'):,} / TEST {sum(v for (s,_),v in n_raw.items() if s=='TEST'):,})",
    f"- 깨진 파일: {len(broken)}건 / 이미지 모드: {dict(modes)}",
    f"- 내용이 같은 이미지 그룹: {len(dup_groups)}개 (여분 복사본 {extra_copies}장)",
    f"- 원본 TRAIN과 TEST에 동시에 있는 이미지: {leak}건 (그대로 두면 test 누수)",
    f"- O/R 양쪽에 걸친 이미지: {cross_cls}건 (라벨 모호 -> 제거)",
    f"- 중복 제거 후: {total_after:,}장",
    f"- 이미지 크기: 가로 {w.min()}~{w.max()}, 세로 {h.min()}~{h.max()} -> 224x224 로 통일",
    "- 최종 분할: " + ", ".join(f"{s} O={split_n[(s,'O')]:,}/R={split_n[(s,'R')]:,}" for s in ("train", "val", "test")),
]
(OUT / "summary.md").write_text("\n".join(md), encoding="utf-8")
print("\n".join(md))
