[< Back to Root](../README.md)

# 06. Efficient & Open Source (The LLaMA Moment)

The release of **LLaMA** (Meta) triggered the "iPhone moment" for Open Source AI, proving that smaller, well-trained models could rival giant closed models.

## 1. The LLaMA Family

- **Philosophy**: Train smaller models longer (Chinchilla optimal ++) on purely public data.
- **Impact**: Allowed researchers and hobbyists to run GPT-3 class models on consumer GPUs.

## 2. Parameter Efficient Fine-Tuning (PEFT)

Fine-tuning all 7B+ parameters is expensive. PEFT methods freeze most parameters and train only a small subset or adapter.

### LoRA (Low-Rank Adaptation)

- **Concept**: Decompose the weight update matrix $\Delta W$ into two low-rank matrices $A$ and $B$.
- **Result**: Reduces trainable parameters by 10,000x with almost no performance drop.

### QLoRA (Quantized LoRA)

- **Concept**: Use **4-bit Quantization** (NF4) for the base model while training LoRA adapters.
- **Requirement**: Can fine-tune a 65B model on a single 48GB GPU (instead of 780GB memory).

## 3. MoE (Mixture of Experts)

- **Representative**: **Mistral (Mixtral 8x7B)**.
- **Mechanism**: The model has many "expert" sub-networks. For each token, a router selects only a few (e.g., 2) experts to process it.
- **Benefit**: Huge defined capacity (e.g., 47B params) but fast inference cost (e.g., active 12B params).

---

## PEFT vs Full Fine-Tuning

| Feature         | Full Fine-Tuning              | LoRA / QLoRA            |
| :-------------- | :---------------------------- | :---------------------- |
| **GPU Memory**  | Massive (Requires A100s)      | Low (Runs on Colab/RTX) |
| **Speed**       | Slow                          | Fast                    |
| **Storage**     | Checkpoint = Model Size (GBs) | Adapter = Tiny (MBs)    |
| **Performance** | Best possible                 | Near match (99%+)       |
