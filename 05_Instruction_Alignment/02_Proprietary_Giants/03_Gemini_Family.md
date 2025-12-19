[< Go to Parent](README.md)

# Gemini (Google DeepMind)

## 1. Detailed Description

### Definition

**Gemini** is Google's most capable AI model, built from the ground up to be **Natively Multimodal**. It integrates the capabilities of T5, PaLM, and DeepMind's Flamingo/AlphaGo research.

### Key Characteristics

- **Native Multimodal**: It was trained on interleaved sequences of text, images, audio, and video from the start. (Unlike GPT-4 which likely has separate vision encoders glued to an LLM).
- **Long Context**: Gemini 1.5 Pro supports a **1 Million+ token** context window (processing up to 1 hour of video or 30k lines of code).

---

## 2. Architecture & Tech Highlighs

### A. Interleaved Inputs

Gemini processes distinct modalities as tokens in a unified embedding space.

- Input sequence: `[Text Token] [Image Token] [Audio Token] [Text Token] ...`
- This allows "reasoning across modalities" (e.g., watching a video and answering questions about the audio timing).

### B. Efficient Attention (Ring Attention)

To handle 1M+ tokens, Gemini likely uses **Ring Attention** or similar variations to distribute the attention calculation across blocks of TPUs without memory bottlenecks.

---

## 3. Family Sizes

| Model     | Size                         | Use Case                            |
| :-------- | :--------------------------- | :---------------------------------- |
| **Nano**  | On-device (1.8B / 3.2B)      | Pixel Phone, Galaxy S24             |
| **Flash** | Low latency, High throughput | Chatbots, Summarization             |
| **Pro**   | Best All-rounder             | Complex Reasoning, Coding           |
| **Ultra** | Massive Scale                | Scientific Discovery, Hardest Tasks |

### Visual Diagram

```mermaid
graph LR
    Video[Video] --> Encoder
    Audio[Audio] --> Encoder
    Text[Text] --> Encoder

    Encoder --> Joint[Joint Embedding Space]
    Joint --> Transformer[Transformer Core]
    Transformer --> Output[Text / Image / Code]
```
