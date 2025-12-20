[< 返回上级](README.md)

# ReAct (推理 + 行动)

## 1. 详细描述

### 定义

**ReAct** 是一个提示框架，LLM 在其中交错进行 **推理 (Reasoning)**（思维）和 **行动 (Acting)**（工具使用）。它防止模型仅仅产生幻觉行为或在没有计划的情况下盲目行动。

### 历史

- **论文**: "ReAct: Synergizing Reasoning and Acting in Language Models" (Yao et al., ICLR 2023).

---

## 2. 循环: 思考, 行动, 观察

标准 LLM 就像“缸中之脑”。ReAct 给了它们双手（工具）和眼睛（观察）。

- **Thought (思维)**: 模型推理下一步该做什么。_"我需要先搜索苹果的股价。"_
- **Action (行动)**: 模型发出命令。`Search["Apple stock price"]`
- **Observation (观察)**: 环境（Python 脚本）执行命令并返回结果。_"180.5 USD"_
- **Thought (思维)**: _"现在我需要将其与微软进行比较。"_ ...

### 提示模板示例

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

## 3. 可视化图表

![Mermaid Diagram](../../../assets/images/mermaid_fc282513.png)

---

## 4. 代码实现 (Python)

**ReAct Agent** 的核心循环。

```python
def react_agent_loop(query, max_steps=5):
    prompt = f"Question: {query}\n"

    for step in range(max_steps):
        # 1. 思维 & 行动生成
        # 将 "Thought:" 附加到提示以诱导推理
        prompt += f"Thought {step+1}:"
        response = llm.generate(prompt, stop=["Observation:"])
        # 响应: " I need to search... \nAction 1: Search[...]"

        prompt += response

        # 2. 解析行动
        action_name, action_arg = parse_action(response)

        if action_name == "Finish":
            return action_arg

        # 3. 执行 (观察)
        result = execute_tool(action_name, action_arg)

        # 4. 附加观察
        prompt += f"\nObservation {step+1}: {result}\n"

    return "Timeout: Could not find answer."
```

---

## 5. Engineering Insights

### 解析稳定性

- 构建 Agent 的最大挑战是 **输出解析**。
- 模型经常输出 `Action: search` 而不是 `Action: Search[...]` 或者忘记关闭括号。
- **修复**: 使用函数调用 (Function Calling, OpenAI) 或工具使用 API (Anthropic)，它们强制执行 JSON 输出，而不是依赖原始文本的正则表达式解析。

### 上下文窗口问题

- 提示随着每一步而增长（思维 + 行动 + 观察 + 思维...）。
- 对于复杂的任务，你很快就会达到 4k/8k 的限制。
- **解决方案**: 长时间运行的 Agent 需要“记忆修剪” (Memory Pruning)（总结旧的观察结果）。
