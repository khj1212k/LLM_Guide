[< Go to Parent](README.md)

# Claude (Anthropic)

## 1. Detailed Description

### Definition

**Claude** is a family of LLMs developed by **Anthropic**, a company founded by former OpenAI researchers with a focus on **AI Safety**.

### Key Characteristics

- **Safety First**: Designed to be "Helpful, Honest, and Harmless". hard-to-jailbreak.
- **Large Context**: Claude 3 supports a **200k+ token** window with almost perfect recall ("Needle in a Haystack").

---

## 2. Constitutional AI (RLAIF)

Unlike RLHF which relies on human preferences, Claude uses **AI Feedback**.

### Phase 1: Guided Critique & Revision

1.  **Generate**: Model generates a response that might be harmful.
2.  **Critique**: The model crtiques its own response based on a set of rules (The Constitution).
    - _Rule Example: "Please choose the response that is most helpful, honest, and harmless."_
3.  **Revise**: The model rewrites the response to be aligned.
4.  **Fine-tune**: Train the model on these (Prompt, Revised Response) pairs (SL).

### Phase 2: RLAIF (Reinforcement Learning from AI Feedback)

1.  **Feedback**: An AI model (instead of a human) generates preferences ($A > B$) based on the Constitution.
2.  **RL**: Train a Preference Model and optimize the policy using PPO.

### Benefits

- **Scalability**: No need for expensive human labelers.
- **Transparency**: Alignment values are explicitly written in the "Constitution" (text), not hidden in the labelers' minds.

---

## 3. Claude 3 Family

| Model      | Role                  | Equivalent                |
| :--------- | :-------------------- | :------------------------ |
| **Haiku**  | Fast, Cheap           | GPT-3.5 Turbo / LLaMA 70B |
| **Sonnet** | Balanced (Enterprise) | GPT-4 Turbo               |
| **Opus**   | Powerful Reasoning    | GPT-4o / Gemini 1.5 Pro   |

```mermaid
graph TD
    Harmful[Harmful Prompt] --> Model[Base Model]
    Model --> Toxic[Toxic Response]

    Toxic --> Critique[Critique based on Constitution]
    Critique --> Revision[Revised Response]

    subgraph "Constitutional Training"
    Harmful --> Revision -- "Supervised Learning" --> AlignedModel
    end
```
