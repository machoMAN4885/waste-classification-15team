"""
freeze vs unfreeze 비교표 생성 (4_run_eval.py 실행 후 사용)
  - results/results_table.csv (test 지표) + teacher_history*.json (학습 시간, val) 을 합쳐
    results/freeze_vs_unfreeze.csv / .md / .png 를 만든다.
"""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"

runs = {
    "freeze": ("Teacher-ResNet18-freeze", ROOT / "teacher_history.json"),
    "unfreeze": ("Teacher-ResNet18-unfreeze", ROOT / "teacher_history_unfreeze.json"),
}

metrics = {r["model_name"]: r for r in csv.DictReader(open(OUT / "results_table.csv", encoding="utf-8"))}
rows = {}
for key, (name, hpath) in runs.items():
    h = json.loads(hpath.read_text(encoding="utf-8"))
    m = metrics[name]
    rows[key] = {
        "model": name,
        "test_acc": float(m["accuracy"]), "precision": float(m["precision"]),
        "recall": float(m["recall"]), "f1": float(m["f1"]),
        "best_val_acc": max(h["val_acc"]),
        "total_train_sec": sum(h["epoch_time_sec"]),
        "sec_per_epoch": sum(h["epoch_time_sec"]) / len(h["epoch_time_sec"]),
        "hist": h,
    }

f, u = rows["freeze"], rows["unfreeze"]
ratio = u["total_train_sec"] / f["total_train_sec"]
cols = ["model", "test_acc", "precision", "recall", "f1", "best_val_acc", "total_train_sec", "sec_per_epoch"]

with open(OUT / "freeze_vs_unfreeze.csv", "w", newline="", encoding="utf-8") as fp:
    w = csv.writer(fp)
    w.writerow(cols)
    for r in (f, u):
        w.writerow([r[c] if isinstance(r[c], str) else round(r[c], 4) for c in cols])

lines = ["| 모델 | Test Acc | Precision | Recall | F1 | Best Val Acc | 총 학습시간(s) | epoch당(s) |",
         "|---|---|---|---|---|---|---|---|"]
for r in (f, u):
    lines.append(f"| {r['model']} | {r['test_acc']:.4f} | {r['precision']:.4f} | {r['recall']:.4f} | "
                 f"{r['f1']:.4f} | {r['best_val_acc']:.4f} | {r['total_train_sec']:.0f} | {r['sec_per_epoch']:.1f} |")
lines += ["", f"- Test Acc 차이(unfreeze - freeze): {u['test_acc'] - f['test_acc']:+.4f}",
          f"- 학습 시간: unfreeze는 freeze의 {ratio:.2f}배"]
(OUT / "freeze_vs_unfreeze.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for key, r in rows.items():
    ax[0].plot(range(1, len(r["hist"]["val_acc"]) + 1), r["hist"]["val_acc"], label=key)
ax[0].set_title("Val Accuracy"); ax[0].set_xlabel("Epoch"); ax[0].legend()
ax[1].bar(["freeze", "unfreeze"], [f["total_train_sec"], u["total_train_sec"]])
ax[1].set_title("Total train time (s)")
fig.tight_layout(); fig.savefig(OUT / "freeze_vs_unfreeze.png"); plt.close(fig)
