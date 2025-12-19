[< Go to Parent](README.md)

# Grok (xAI)

## 1. Detailed Description

### Definition

**Grok** is an LLM developed by Elon Musk's **xAI**. It distinguishes itself with **Real-time Knowledge** (via X/Twitter) and a "Spicy" (witty/rebellious) personality.

### Key Characteristics

- **Real-time**: Access to the X firehose allows it to answer questions about breaking news instantly.
- **Fun Mode**: Willing to answer controversial questions or tell jokes that other "safe" AIs refuse.

---

## 2. Technology Stack

### A. Infrastructure (Rust + JAX)

Unlike most labs using Python + PyTorch, xAI built a custom training stack using **Rust** and **JAX**.

- **Reason**: To orchestrate massive training runs across tens of thousands of GPUs with higher reliability and deterministic behavior.

### B. Grok-1 Architecture

- **Parameter Count**: 314 Billion (Massive).
- **Architecture**: **Mixture of Experts (MoE)**.
  - 8 Experts.
  - 2 active experts per token.
  - Active parameters: ~86B.
- **Open Weights**: xAI released the raw weights of Grok-1 on BitTorrent, making it the largest open-weights model available.

---

## 3. Comparison

| Feature              | GPT-4 / Claude        | Grok                 |
| :------------------- | :-------------------- | :------------------- |
| **Knowledge Cutoff** | 6 months ~ 1 year ago | **Real-time (Now)**  |
| **Tone**             | Formal, Safe          | **Witty, Sarcastic** |
| **Access**           | API / Web             | **X Premium+**       |

```mermaid
graph TD
    UserQuery[User: What happened just now?]

    subgraph xAI_System
    Grok[Grok LLM]
    X_Data[X (Twitter) Real-time Stream]

    Grok -- "Retrieves" --> X_Data
    X_Data -- "Live Tweets" --> Grok
    end

    Grok --> Answer["Answer with Live Info"]
```
