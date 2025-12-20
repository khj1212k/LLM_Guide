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

![Mermaid Diagram](../../../assets/images/mermaid_fc282513.png)

---

## 4. Implementation Code (Python)

The core loop of a **ReAct Agent**.

```python
def react_agent_loop(query, max_steps=5):
    prompt = f"Question: {query}\n"

    for step in range(max_steps):
        # 1. Thought & Action Generation
        # Append "Thought:" to prompt to induce reasoning
        prompt += f"Thought {step+1}:"
        response = llm.generate(prompt, stop=["Observation:"])
        # Response: " I need to search... \nAction 1: Search[...]"

        prompt += response

        # 2. Parse Action
        action_name, action_arg = parse_action(response)

        if action_name == "Finish":
            return action_arg

        # 3. Execution (Observation)
        result = execute_tool(action_name, action_arg)

        # 4. Append Observation
        prompt += f"\nObservation {step+1}: {result}\n"

    return "Timeout: Could not find answer."
```

---

## 5. Engineering Insights

### Parsing Stability

- The biggest challenge in building agents is **Output Parsing**.
- Models often output `Action: search` instead of `Action: Search[...]` or forget to close brackets.
- **Fix**: Use Function Calling (OpenAI) or Tool Use API (Anthropic) which enforces JSON output, rather than relying on regex parsing of raw text.

### Context Window Issues

- The prompt grows with every step (Thought + Action + Observation + Thought...).
- For complex tasks, you quickly hit 4k/8k limits.
- **Solution**: "Memory Pruning" (summarizing old observations) is required for long-running agents.
