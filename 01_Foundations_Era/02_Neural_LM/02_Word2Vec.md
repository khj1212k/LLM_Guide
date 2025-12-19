[< 상위 폴더로 이동](README.md)

# Word2Vec (Word Embeddings)

## 1. 상세 설명 (Detailed Description)

### 정의 (Definition)

**Word2Vec**은 2013년 구글(Mikolov et al.)이 발표한 기법으로, 단어를 고정된 크기의 **밀집 벡터(Dense Vector)**로 변환하여 단어 간의 **의미적 유사성**을 수치화합니다.

### 특징

- **분산 표현 (Distributed Representation)**: 단어의 의미가 벡터의 여러 차원에 분산되어 저장됩니다.
- **연산 가능성**: `King - Man + Woman = Queen` 처럼, 단어 의미를 벡터 사칙연산으로 추론할 수 있습니다.

---

## 2. 학습 방법

비지도 학습(Unsupervised Learning)으로, "비슷한 문맥을 가진 단어는 의미도 비슷하다"는 가설을 이용합니다.

1.  **CBOW (Continuous Bag of Words)**: 주변 단어들로 중심 단어를 예측.
2.  **Skip-gram**: 중심 단어로 주변 단어들을 예측. (데이터가 적을 때 유리)
