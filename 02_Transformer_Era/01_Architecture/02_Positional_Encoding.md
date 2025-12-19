[< 상위 폴더로 이동](README.md)

# 위치 인코딩 (Positional Encoding)

## 1. 상세 설명 (Detailed Description)

### 정의 (Definition)

**위치 인코딩**은 순서 정보가 없는 트랜스포머(Self-Attention)에 단어의 **위치(순서) 정보**를 주입(Add)해주는 기술입니다.

## 2. 작동 원리 (Operating Principle)

### A. Sinusoidal Encoding (Original Transformer)

고정된(Fixed) 패턴의 사인/코사인 파동을 더해줍니다. 파장의 주기(Frequency)를 다양하게 하여 모델이 위치를 식별하게 합니다.

$$ PE*{(pos, 2i)} = \sin(pos / 10000^{2i/d*{model}}) $$
$$ PE*{(pos, 2i+1)} = \cos(pos / 10000^{2i/d*{model}}) $$

- $pos$: 토큰의 위치 (0, 1, 2...)
- $i$: 임베딩 차원의 인덱스
- **특징**: 학습 데이터보다 긴 문장이 들어와도 (이론상) 외삽(Extrapolation)이 가능합니다.

### B. RoPE (Rotary Positional Embedding)

최신 LLM(LLaMA, PaLM 등)의 표준입니다. 벡터를 더하는(+) 대신, **회전(Rotation)** 시킵니다.

- **개념**: 두 단어의 "절대 위치"가 아니라 "상대적 거리"($m-n$)가 내적(Dot Product) 값에 영향을 주도록 설계했습니다.
- **수식**: 2차원 벡터 $(x_1, x_2)$를 각도 $\theta$만큼 회전.
  $$ \begin{pmatrix} x_1' \\ x_2' \end{pmatrix} = \begin{pmatrix} \cos m\theta & -\sin m\theta \\ \sin m\theta & \cos m\theta \end{pmatrix} \begin{pmatrix} x_1 \\ x_2 \end{pmatrix} $$
- **장점**: 문맥 길이를 확장(Scaling)하기가 훨씬 유리하며, 긴 글에서도 성능 저하가 적습니다.

---

## 3. 종류 비교

| 방식     | Sinusoidal           | Learnable         | RoPE                     | ALiBi              |
| :------- | :------------------- | :---------------- | :----------------------- | :----------------- |
| **방법** | 함수값 더하기 (+)    | 파라미터 학습 (+) | **벡터 회전 (Rotation)** | Attention Bias (+) |
| **특징** | 절대 위치            | 절대 위치 (BERT)  | **상대 위치**            | 거리 페널티        |
| **사용** | Original Transformer | BERT, GPT-2       | **LLaMA, Mistral, PaLM** | BLOOM, MPT         |
