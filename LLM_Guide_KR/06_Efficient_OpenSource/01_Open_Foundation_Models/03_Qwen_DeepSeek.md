[< 상위 폴더로 이동](README.md)

# Qwen (Alibaba) & DeepSeek (DeepSeek AI)

## 1. 상세 설명

### 정의

LLaMA와 GPT-4에 효과적으로 경쟁하는 중국의 오픈 가중치(Open-weights) 모델들로, 특히 **수학(Math)**, **코드(Code)**, **추론(Reasoning)**에서 뛰어난 성능을 보입니다.

---

## 2. DeepSeek-V2/V3 아키텍처

DeepSeek은 추론 비용을 낮추기 위해 중요한 아키텍처 혁신을 도입했습니다.

### A. MLA (Multi-Head Latent Attention)

표준 멀티 헤드 어텐션(MHA)은 거대한 키-값(KV) 캐시 병목 현상이 있습니다.
MLA는 KV 헤드를 단일 **잠재 벡터 (Latent Vector)**로 압축합니다.

- **MHA**: 토큰 당 $d_k \times h$ 헤드를 저장합니다.
- **MLA**: 입력을 저랭크 잠재 벡터 $c_{KV}$로 투영한 다음, 연산 중에 즉석에서 키/값으로 다시 투영합니다.
- **장점**: KV 캐시 VRAM 사용량을 획기적으로 줄여(최대 93% 감소), 매우 큰 배치 크기를 가능하게 합니다.

### B. DeepSeek-MoE

8개의 거대한 전문가를 사용하는 Mixtral과 달리, DeepSeek은 많은 **세분화된 전문가 (fine-grained experts)**(예: 64개)를 사용하고 그 중 다수(예: 8개)를 활성화합니다.

- **공유 전문가 (Shared Experts)**: 일부 전문가는 항상 활성화되어 일반적인 지식을 포착하고, 라우팅된 전문가들은 전문 지식을 포착합니다.

---

## 3. Qwen (Tongyi Qianwen)

**Qwen-2** 시리즈 (0.5B ~ 72B)는 범용성에 중점을 둡니다.

- **코드/수학**: 방대한 양의 합성 코드 및 수학 데이터로 사전 학습되었습니다.
- **GQA**: 빠른 추론을 위해 그룹 쿼리 어텐션(Grouped Query Attention)을 사용합니다.
- **Dual Chunk Attention**: 128k 컨텍스트 윈도우를 효율적으로 처리하기 위해 어텐션을 청크로 나눕니다.

### 시각화 다이어그램 (MLA)

```mermaid
graph TD
    Input[Input Hidden State] --> DownProj[Down Projection W_DKV]
    DownProj --> Latent[Latent Vector c_KV<br>(Compressed KV)]
    Latent --> UpProjK[Up Projection W_UK]
    Latent --> UpProjV[Up Projection W_UV]
    UpProjK --> Key[Key Heads]
    UpProjV --> Value[Value Heads]
    Key --> Attn[Attention Operation]
    Value --> Attn

    style Latent fill:#f9f,stroke:#333
    style Key fill:#ccf,stroke:#333
    style Value fill:#ccf,stroke:#333
```

---

## 4. Engineering Insights

### DeepSeek의 "가격 전쟁" 아키텍처

- **MLA (메모리)**: KV 캐시를 줄여 GPU 당 10배 더 많은 사용자를 서빙할 수 있습니다.
- **MoE (연산)**: 파라미터의 작은 부분집합(예: DeepSeek-V3의 경우 671B 중 37B 활성)만 활성화하여 FLOPs를 획기적으로 줄입니다.
- 이러한 아키텍처 효율성 덕분에 DeepSeek은 API 가격을 GPT-4의 1/10 수준으로 책정할 수 있었습니다.

### Qwen의 사후 학습 (Post-training) 레시피

- **코드 스위칭**: Qwen-2는 영어와 중국어가 섞인 방대한 데이터로 학습되었습니다.
- **수학**: "거부 샘플링 (Rejection Sampling)" (100개의 솔루션을 생성하고 정답인 것만 유지하여 재학습)을 사용하여 GSM8K 및 MATH 데이터셋에 대해 집중적으로 미세 조정되었습니다.
