[< Go to Parent](README.md)

# Scaling Laws

## 1. Detailed Description

### Definition

**Scaling Laws** describe the predictable relationship between an LLM's performance (Loss) and its key resources: Model Size ($N$), Dataset Size ($D$), and Compute ($C$). They follow a **Power Law**.

### History

- **Kaplan et al. (OpenAI, 2020)**: "Model size is king." (Led to GPT-3).
- **Chinchilla (DeepMind, 2022)**: "Data matters just as much." (Led to modern efficient models like LLaMA).

---

## 2. Operating Principle

### A. Kaplan's Power Law

Tests showed loss decreases linearly as resources increase exponentially:
$$ L(N) \approx (N_c / N)^\alpha $$
$$ L(D) \approx (D_c / D)^\beta $$

- **Implication**: To halve the error, you need $\approx$10x more parameters.

### B. Chinchilla Optimality

DeepMind asked: "For a fixed compute budget ($C$), what is the optimal $N$ and $D$?"

$$ N*{opt} \propto C^{0.5}, \quad D*{opt} \propto C^{0.5} $$

- **The Golden Ratio**: **20 Tokens per Parameter**.
  - If you have a 10B model, you should train on at least 200B tokens.
  - GPT-3 (175B) was trained on 300B tokens $\to$ **Undertrained** (Should have been ~3.5T).
  - LLaMA (65B) was trained on 1.4T tokens $\to$ **Optimal**.

---

## 3. Visual Diagram

![Mermaid Diagram](../../../assets/images/mermaid_80be0712.png)

---

## 4. Engineering Insights

### Data Quality vs Quantity

- **Gopher (DeepMind)** showed that model performance saturates if data quality is low, regardless of scale.
- **Deduping**: Removing duplicate data is critical. Using data repeated 4-5 times can lead to severe degradation (Double Descent).

### The "Compute Optimal" Frontier

- **Chinchilla's Legacy**: Almost all models after 2022 (LLaMA, Falcon, Mistral) follow the Chinchilla scaling (or over-train beyond it).
- **Inference Cost**: LLaMA over-trains (training on trillions of tokens for a smaller model) because **Inference Cost** is usually more expensive than **Training Cost** in the long run. A smaller, over-trained model is cheaper to serve.
