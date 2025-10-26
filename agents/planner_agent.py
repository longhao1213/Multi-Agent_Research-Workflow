# D:\PythonProject\PythonProject\agents\planner_agent.py

import os
from typing import List

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field # 使用 pydantic 库
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.runnables import Runnable

from core.shared_state import ResearchState

# 导入 LLM 配置
from core.llm import get_default_llm

# 获取 LLM 实例
llm = get_default_llm()

# 定义规划智能体的输出结构
class PlannerOutput(BaseModel):
    research_plan: List[str] = Field(
        description="从用户查询中提取的子问题或搜索主题列表。"
    )
    needs_clarification: bool = Field(
        description="如果用户查询过于模糊需要立即澄清，则为 True，否则为 False。"
    )
    clarification_question: str = Field(
        description="如果 needs_clarification 为 True，则这是需要向用户提出的澄清问题。"
    )

# 定义规划智能体的提示模板
planner_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", """你是一个高级研究规划师。你的任务是分析用户的研究查询，将其分解为可执行的搜索主题，并判断该查询是否足够清晰以继续进行，或者是否需要立即向用户澄清。

基于用户的查询：“{user_query}”

请以以下 JSON 格式提供你的输出：
```json
{{
    "research_plan": ["子问题 1", "子问题 2", ...],
    "needs_clarification": true/false,
    "clarification_question": "如果 needs_clarification 为 true，应该问什么问题？"
}}
```

示例：
用户查询：“告诉我关于人工智能的信息。”
输出：
```json
{{
    "research_plan": ["什么是人工智能？", "人工智能的主要应用", "人工智能的当前趋势"],
    "needs_clarification": true,
    "clarification_question": "您能具体说明您对人工智能的哪个方面感兴趣吗（例如：历史、应用、伦理、最新进展）？"
}}
```

示例：
用户查询：“总结 2024 年人工智能的最新进展。”
输出：
```json
{{
    "research_plan": ["2024 年人工智能的重大突破", "2024 年新人工智能模型的影响", "2024 年人工智能的伦理考量"],
    "needs_clarification": false,
    "clarification_question": ""
}}
```
"""),
        ("human", "现在，处理用户的查询：{user_query}"),
    ]
)

# 创建规划智能体的 LangChain Runnable
planner_runnable: Runnable[dict, PlannerOutput] = planner_prompt | llm | PydanticOutputParser(pydantic_object=PlannerOutput)

# 定义LangGraph节点函数
def call_planner_agent(state: ResearchState) -> ResearchState:
    """
    LangGraph节点函数
    调用规划智能体，根据用户查询生成研究计划，并更新ResearchState
    :param state:
    :return:
    """
    print("---调用规划智能体---")
    # 从当前节点中获取user_query
    user_query = state["user_query"]
    # 调用智能体
    planner_output = planner_runnable.invoke({"user_query": user_query})
    # 根据规划智能体的输出，更新LangGraph的共享状态
    # 注意：TypeDict允许直接更新字段
    state["research_plan"] = planner_output.research_plan
    if planner_output.needs_clarification:
        state["clarification_question"] = planner_output.clarification_question
        state["critique_decision"] = "needs_clarification"
    else:
        # 如果不需要澄清，设置一个初始决策，表示计划已经生成，可以进行下一步
        state["critique_decision"] = "initial_plan_ready"
        state["clarification_question"] = ""
        if state["research_plan"]:
            state["current_search_query"] = state["research_plan"][0]
        else:
            state["current_search_query"] = user_query

    print(f"规划智能体输出：{planner_output}")
    # 返回更新后的状态，这将传递给LangGraph的下一个节点
    return state


if __name__ == "__main__":
    print("---测试规划智能体---")
    
    # 测试用例 1: 明确的查询
    test_query_1 = "总结 2024 年人工智能的最新进展。"
    print(f"\n测试查询 1: {test_query_1}")
    output_1 = planner_runnable.invoke({"user_query": test_query_1})
    print(f"输出 1:\n{output_1.model_dump_json(indent=2)}")

    # 测试用例 2: 模糊的查询
    test_query_2 = "告诉我关于宇宙的信息。"
    print(f"\n测试查询 2: {test_query_2}")
    output_2 = planner_runnable.invoke({"user_query": test_query_2})
    print(f"输出 2:\n{output_2.model_dump_json(indent=2)}")

    # 测试用例 3: 另一个模糊的查询
    test_query_3 = "帮我写个东西。"
    print(f"\n测试查询 3: {test_query_3}")
    output_3 = planner_runnable.invoke({"user_query": test_query_3})
    print(f"输出 3:\n{output_3.model_dump_json(indent=2)}")