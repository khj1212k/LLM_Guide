[< Go to Parent](README.md)

# AutoGPT (Autonomous Agent)

## 1. Detailed Description

### Definition

**AutoGPT** is an experimental open-source project that attempts to make GPT-4 fully autonomous. Given a high-level **Goal**, it recursively generates its own **Tasks**, executes them, and critiques its own performance until the goal is met.

### Key Difference

- **ChatGPT**: User Prompts $\to$ Answer. (Passive).
- **AutoGPT**: User Goal $\to$ Loop (Plan $\to$ Act $\to$ Critique) $\to$ Result. (Active).

---

## 2. The Core Loop

1.  **Think**: What is my current state? What is the ultimate goal?
2.  **Plan**: Break down the goal into a todo-list.
3.  **Critique**: Check if the plan is feasible. _"I shouldn't just Google blindly, I should be specific."_
4.  **Act**: Use tools (File System, Web Browser, Code Execution).
5.  **Memory**: Store findings in a Vector DB (e.g., Pinecone) to recall later (Long-term Memory).

# 3. Limitations (Why isn't it reliable yet?)

- **Looping**: Often gets stuck in infinite loops trying to perfect a task.
- **Cost**: Burns through API credits rapidly.
- **Fragility**: One bad search result can derail the entire chain of thought.

```mermaid
graph TD
    Goal[User Goal] --> TaskQueue
    TaskQueue -- "Pop Task" --> AgentCore

    subgraph "Execution Cycle"
    AgentCore --> Think[Think & Plan]
    Think --> Critique[Self-Reflection]
    Critique --> Act[Execute Tool]
    Act --> Result[Observation]
    Result --> Memory[Vector DB]
    end

    Memory -- "Context" --> AgentCore
    Result -- "New Tasks" --> TaskQueue
```
