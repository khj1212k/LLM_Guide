[< 상위 폴더로 이동](README.md)

# LLaMA Family (Meta)

## 1. 상세 설명 (Detailed Description)

### 정의 (Definition)

**LLaMA (Large Language Model Meta AI)**는 Meta(페이스북)가 발표한 오픈 웨이트(Open-Weight) 모델입니다. 작지만 강력하게 학습(Chinchilla-optimal training)시켜, 일반 GPU에서도 돌릴 수 있는 "연구자와 개발자 친화적인" 모델을 목표로 합니다.

### 역사 (History)

- **LLaMA 1 (2023.02)**: 7B, 13B, 30B, 65B 모델 공개. GPT-3 (175B)보다 훨씬 작은 65B 모델이 유사한 성능을 보여 센세이션을 일으킴.
- **LLaMA 2 (2023.07)**: 라이센스 완화. 상업적 이용 가능. 최대 70B 모델 및 Chat(Instruction-tuned) 버전 함께 공개.
- **LLaMA 3 (2024)**: 8B, 70B, 405B 모델. 토크나이저 및 아키텍처 개선. 최상위 오픈소스 성능.

### 주요 특징 (Key Characteristics)

- **효율적 학습**: 1.4T 토큰 이상의 공개 데이터로만 학습 (The Pile, Common Crawl 등).
- **커뮤니티 생태계**: Alpaca, Vicuna, WizardLM 등 무수히 많은 커뮤니티 파생 모델(Fine-tunes)의 기반이 되었습니다.

---

## 2. 시각적 다이어그램

```mermaid
graph TD
    LLaMA1[LLaMA 1 (2023.02)] --> Community[Community Fine-tunes]
    Community --> Alpaca & Vicuna & Others[Alpaca, Vicuna, ...]

    LLaMA1 --> LLaMA2[LLaMA 2 (2023.07)]
    LLaMA2 -- Commercial License --> LLaMA2Chat[LLaMA 2 Chat]

    LLaMA2 --> LLaMA3[LLaMA 3 (2024)]
    LLaMA3 --> LLaMA3_405B[405B (SOTA Open)]
```
