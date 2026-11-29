"""
[A 역할 ①] 데이터 정리 및 분할
================================
목적: Kaggle 'techsash/waste-classification-data' 데이터셋을
      train / val / test 로 나눠서 저장한다.

전제:
- Kaggle에서 직접 다운로드한 데이터를 아래 경로에 압축 해제해 둔 상태여야 함
    data/raw/  (압축 풀면 보통 DATASET/TRAIN/O, DATASET/TRAIN/R, DATASET/TEST/O, DATASET/TEST/R 구조)
  -> 실제 폴더명은 다운로드 후 꼭 확인해서 RAW_DIR 아래 구조에 맞게 조정할 것
     (Kaggle은 네트워크 제한 때문에 여기서 직접 받을 수 없어서, 팀원이 직접
      kaggle.com에서 다운받아 이 폴더에 넣어줘야 함)

출력:
    data/train/O, data/train/R
    data/val/O,   data/val/R
    data/test/O,  data/test/R
  -> 이렇게 나누면 torchvision.datasets.ImageFolder로 바로 불러올 수 있음
     (ch12 수업에서 쓰는 방식과 동일)

분할 비율: train 70% / val 15% / test 15%, 클래스별 비율 유지(stratify)
"""

import os
import shutil
import hashlib
import random
from pathlib import Path

# ----------------------------------------------------------------------
# 0. 경로 설정 (팀원과 공유할 때 이 부분만 바꾸면 됨)
# ----------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent   # 이 스크립트가 있는 폴더 (어느 PC든 동일하게 동작)
RAW_DIR = ROOT / "DATASET"               # 원본 (TRAIN/TEST 아래 O,R)
OUT_DIR = ROOT / "data"                  # 분할 결과를 저장할 폴더
CLASSES = ["O", "R"]             # O = Organic(유기성), R = Recyclable(재활용)
SPLIT_RATIO = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 42                        # 재현성을 위해 고정 (팀원과 똑같은 결과 나오게)


def collect_images_per_class(raw_dir: Path, cls: str):
    """
    RAW_DIR 아래에서 클래스(cls)에 해당하는 모든 이미지 경로를 모은다.
    Kaggle 원본은 TRAIN/TEST로 이미 나뉘어 있을 수 있는데,
    우리는 그 구분을 무시하고 전부 모아서 "우리 기준"으로 다시 나눈다.
    (원본의 train/test 분할 기준이 우리 실험 설계와 안 맞을 수 있어서)
    """
    found = []
    for sub in raw_dir.rglob(f"*/{cls}/*"):
        if sub.is_file():
            found.append(sub)
    return found


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def dedupe_all(per_class: dict):
    """
    내용이 같은 이미지(원본 TRAIN/TEST 사이에도 중복 존재)를 제거해서
    train/test 사이 데이터 누수를 막는다.
    - 같은 클래스 안 중복: 하나만 남김
    - 서로 다른 클래스에 같은 이미지: 라벨이 모호하므로 양쪽 모두 제거
    """
    seen = {}  # hash -> (cls, path)
    ambiguous = set()
    kept = {c: [] for c in per_class}
    for cls, files in per_class.items():
        for f in sorted(files):
            h = md5(f)
            if h in seen:
                if seen[h][0] != cls:
                    ambiguous.add(h)
                continue
            seen[h] = (cls, f)
    for h, (cls, f) in seen.items():
        if h not in ambiguous:
            kept[cls].append(f)
    n_before = sum(len(v) for v in per_class.values())
    n_after = sum(len(v) for v in kept.values())
    print(f"  중복 제거: {n_before} -> {n_after}장 (교차 클래스 모호 {len(ambiguous)}건 제거)")
    return kept


def split_list(items, ratio: dict, seed: int):
    """
    리스트를 train/val/test로 섞어서 나눈다.
    랜덤 시드를 고정해서 몇 번을 돌려도 같은 결과가 나오게 한다.
    """
    random.Random(seed).shuffle(items)
    n = len(items)
    n_train = int(n * ratio["train"])
    n_val = int(n * ratio["val"])
    return {
        "train": items[:n_train],
        "val": items[n_train:n_train + n_val],
        "test": items[n_train + n_val:],
    }


def copy_files(file_list, dst_dir: Path):
    dst_dir.mkdir(parents=True, exist_ok=True)
    for f in file_list:
        shutil.copy2(f, dst_dir / f.name)


def main():
    print("=== 1단계: 클래스별 원본 이미지 수집 ===")
    per_class = {cls: collect_images_per_class(RAW_DIR, cls) for cls in CLASSES}
    per_class = dedupe_all(per_class)
    for cls in CLASSES:
        images = sorted(per_class[cls])
        print(f"  클래스 {cls}: {len(images)}장")

        print(f"=== 2단계: {cls} 클래스 train/val/test 분할 (비율 {SPLIT_RATIO}) ===")
        splits = split_list(images, SPLIT_RATIO, SEED)

        for split_name, file_list in splits.items():
            dst = OUT_DIR / split_name / cls
            print(f"  -> {split_name}: {len(file_list)}장 -> {dst}")
            copy_files(file_list, dst)

    print("\n완료! data/train, data/val, data/test 폴더를 확인하세요.")
    print("폴더 구조가 ImageFolder 형식(data/train/O, data/train/R ...)과 맞아야")
    print("2_teacher_finetune.py 에서 바로 불러올 수 있습니다.")


if __name__ == "__main__":
    main()
