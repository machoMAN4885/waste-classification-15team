| 모델 | Test Acc | Precision | Recall | F1 | Best Val Acc | 총 학습시간(s) | epoch당(s) |
|---|---|---|---|---|---|---|---|
| Teacher-ResNet18-freeze | 0.9262 | 0.9061 | 0.9322 | 0.9189 | 0.9318 | 634 | 42.3 |
| Teacher-ResNet18-unfreeze | 0.9537 | 0.9522 | 0.9442 | 0.9482 | 0.9617 | 1135 | 75.7 |

- Test Acc 차이(unfreeze - freeze): +0.0275
- 학습 시간: unfreeze는 freeze의 1.79배