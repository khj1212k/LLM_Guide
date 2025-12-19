[< 상위 폴더로 이동](README.md)

# Qwen (Alibaba) & DeepSeek (DeepSeek AI)

## 1. 상세 설명 (Detailed Description)

### 정의 (Definition)

중국 기업들이 공개한 초고성능 오픈 모델들입니다. 벤치마크 점수 상으로는 LLaMA 시리즈를 상회하는 경우가 많으며, 특히 **코딩(Coding)**과 **수학(Math)** 능력에서 탁월한 성능을 보입니다.

---

## 2. Qwen (통이첸원 - Alibaba Cloud)

- **라인업**: Qwen-1.5, Qwen-2 (0.5B ~ 72B ~ 110B).
- **특징**:
  - **다국어 능력**: 중국어와 영어뿐만 아니라 다국어 지원이 훌륭합니다.
  - **통합 성능**: MMLU 등 주요 벤치마크에서 동급 최고의 점수를 자주 기록합니다.
  - **Vision**: Qwen-VL 등 멀티모달 버전도 강력합니다.

---

## 3. DeepSeek (DeepSeek AI)

- **라인업**: DeepSeek-V2, DeepSeek-Coder.
- **특징**:
  - **Coder V2**: 코딩 전용 모델 중 오픈소스 최강자 자리를 다툽니다. GPT-4 Turbo와 코딩 능력으로 경쟁합니다.
  - **MLA (Multi-Head Latent Attention)**: 독자적인 어텐션 구조를 사용하여, KV 캐시 메모리를 획기적으로 줄였습니다. (긴 문맥 처리에 유리).
  - **DeepSeek-MoE**: 매우 잘게 쪼개진(Fine-grained) 전문가 구조를 사용하여 효율성을 극대화했습니다.
