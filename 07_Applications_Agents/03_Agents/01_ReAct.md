[< Go to Parent](README.md)

# ReAct (Reasoning + Acting)

## 1. Detailed Description

### Definition

**ReAct** is a prompting framework where the LLM interleaves **Reasoning** (Thought) and **Acting** (Tool usage). It prevents the model from just hallucinating an action or acting blindly without a plan.

### History

- **Paper**: "ReAct: Synergizing Reasoning and Acting in Language Models" (Yao et al., ICLR 2023).

---

## 2. The Loop: Think, Act, Observe

Standard LLMs act as a "brain in a vat". ReAct gives them hands (Tools) and eyes (Observation).

- **Thought**: The model reasons about what to do next. _"I need to search for Apple's stock price first."_
- **Action**: The model emits a command. `Search["Apple stock price"]`
- **Observation**: The environment (Python script) executes the command and returns the result. _"180.5 USD"_
- **Thought**: _"Now I need to compare it with Microsoft."_ ...

### Prompt Template Example

> You are an agent.
> Question: What is the elevation range of the area that the eastern sector of the Colorado orogeny extends into?
>
> Thought 1: I need to search for Colorado orogeny...
> Action 1: Search[Colorado orogeny]
> Observation 1: The eastern sector extends into the High Plains...
> Thought 2: The eastern sector is High Plains. I need to find High Plains elevation.
> Action 2: Search[High Plains elevation]
> ...

---

## 3. Visual Diagram

```mermaid
graph TD
    Question --> Thought1
    Thought1 --> Action1[Action: Search / Calc]
    Action1 --> Env[Environment / API]
    Env -- "Observation (Result)" --> Thought2
    Thought2 --> Action2
    Action2 --> Env
    Env -- "Observation" --> Thought3
    Thought3 --> Answer[Final Answer]
```
