[< 상위 폴더로 이동](README.md)

# 위치 인코딩 (Positional Encoding)

## 1. 상세 설명 (Detailed Description)

### 정의 (Definition)

**위치 인코딩**은 순서 정보가 없는 트랜스포머(Self-Attention)에 단어의 **위치(순서) 정보**를 주입(Add)해주는 기술입니다.

### 종류

1.  **Sinusoidal (Original)**: 사인/코사인 함수를 이용하여 절대적인 위치 값을 더해줍니다. 학습되지 않는 고정 값입니다.
2.  **Learnable**: 위치 임베딩 자체를 학습시킵니다 (BERT 방식).
3.  **RoPE (Rotary Positional Embedding)**: 최신 LLM(LLaMA 등)의 표준. 절대 위치를 더하는 게 아니라, 벡터를 회전시켜 **'상대적인'** 위치 관계를 보존합니다. 긴 문맥 확장에 유리합니다.
4.  **ALiBi**: Attention Matrix에 거리에 비례한 페널티를 주어, 위치 정보를 주입합니다.
