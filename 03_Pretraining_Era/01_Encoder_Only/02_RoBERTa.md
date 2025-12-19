[< 상위 폴더로 이동](README.md)

# RoBERTa (Robustly Optimized BERT)

## 1. 상세 설명 (Detailed Description)

### 정의 (Definition)

**RoBERTa**는 Facebook AI(현 Meta)가 발표한 모델로, "BERT가 덜 훈련되었다(Undertrained)"는 가설 하에, BERT의 구조를 거의 그대로 두면서 **학습 레시피만 최적화**하여 성능을 대폭 끌어올린 모델입니다.

### 변경점 (vs BERT)

1.  **NSP 제거**: 다음 문장 예측(NSP) 태스크가 오히려 성능에 방해가 된다고 판단하여 제거했습니다.
2.  **Dynamic Masking**: 학습 데이터를 읽을 때마다 마스킹 위치를 매번 다르게 바꿔주어, 데이터 효율을 높였습니다.
3.  **더 많은 데이터, 더 큰 배치**: BERT보다 10배 많은 데이터(160GB)와 더 큰 배치 사이즈(8k)로 더 오래 학습했습니다.

---

## 2. 시사점

새로운 아키텍처를 발명하는 것보다, **기본에 충실하게 더 많이, 더 잘 학습시키는 것(Recipe)**이 중요하다는 것을 증명했습니다.
