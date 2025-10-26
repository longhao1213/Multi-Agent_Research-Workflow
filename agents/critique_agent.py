# D:\PythonProject\PythonProject\agents\critique_agent.py
import json
import os
from typing import List, Literal, Optional, Dict, Any

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langchain_core.output_parsers import PydanticOutputParser # 使用 PydanticOutputParser
from langchain_core.runnables import Runnable

from core.llm import get_default_llm
from agents.search_agent import SearchOutput # 导入 SearchOutput 用于提示词中的类型提示
from core.shared_state import ResearchState

llm = get_default_llm()

# 定义评估智能体的输出结构
class CritiqueOutput(BaseModel):
    decision: Literal["sufficient", "needs_more_search", "needs_clarification"] = Field(
        description="评估搜索结果后的决策。"
    )
    reason: str = Field(
        description="做出该决策的原因。"
    )
    clarification_question: Optional[str] = Field(
        default=None,
        description="如果决策是 'needs_clarification'，则这是需要向用户提出的澄清问题，否则为空。"
    )

# 定义评估智能体的提示模板
critique_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", """你是一个专业的评估员，负责审查搜索结果的质量和相关性。

你的任务是根据原始研究查询和提供的搜索结果，判断这些结果是否足以回答查询。

原始研究查询："{user_query}"
搜索结果：
{search_results}

请根据以下 JSON 格式提供你的输出：
```json
{{
    "decision": "sufficient" | "needs_more_search" | "needs_clarification",
    "reason": "做出该决策的原因。",
    "clarification_question": "如果 decision 是 'needs_clarification'，则这是需要向用户提出的澄清问题，否则为空。"
}}
```

决策说明：
- "sufficient": 搜索结果足以回答原始查询，可以进行总结。
- "needs_more_search": 搜索结果不足、不相关或质量不高，需要进行更多搜索。
- "needs_clarification": 原始查询本身可能不够清晰，需要向用户提问以获取更多信息。

现在，请评估这些搜索结果。
"""),
        ("human", "请评估以下搜索结果：\n原始查询: {user_query}\n搜索结果: {search_results}"),
    ]
)

# 创建评估智能体的 LangChain Runnable
critique_runnable: Runnable[Dict[str, Any], CritiqueOutput] = critique_prompt | llm | PydanticOutputParser(pydantic_object=CritiqueOutput)

# 评估智能体的LangGraph节点函数
def call_critique_agent(state: ResearchState) -> ResearchState:
    """
    LangGraph节点函数
    调用评估智能体，根据搜索结果和原始查询执行评估，并更新ResearchState
    :param state:
    :return:
    """
    print("---调用评估智能体---")
    # 从state中读取所需信息
    user_query = state["user_query"]
    raw_search_result = state["raw_search_results"]

    # 格式化搜索结果
    search_result_str = json.dumps(raw_search_result,indent=2,ensure_ascii=False)

    # 调用评估智能体
    critique_output = critique_runnable.invoke({
        "user_query": user_query,
        "search_results": search_result_str
    })
    # 更新state
    state["critique_decision"] = critique_output.decision
    state["clarification_question"] = critique_output.clarification_question

    print(f"评估智能体输出：{critique_output.decision}")

    return state

if __name__ == "__main__":
    print("---测试评估智能体---")

    # 模拟搜索结果
    from agents.search_agent import SearchOutput, SearchResult
    
    # 测试用例 1: 足够充分的搜索结果
    test_user_query_1 = "总结 2024 年人工智能的最新进展。"
    test_search_results_1 = SearchOutput(results=[
        SearchResult(title="AI 2024 年十大突破", url="http://example.com/ai-breakthroughs", content="详细介绍了2024年AI在各个领域的最新技术突破和应用。"),
        SearchResult(title="生成式AI的未来", url="http://example.com/generative-ai", content="探讨了2024年生成式AI的发展趋势和挑战。")
    ])
    print(f"\n测试查询 1: {test_user_query_1}")
    print(f"模拟搜索结果 1:\n{test_search_results_1.model_dump_json(indent=2)}")
    output_1 = critique_runnable.invoke({"user_query": test_user_query_1, "search_results": test_search_results_1.model_dump_json()})
    print(f"输出 1:\n{output_1.model_dump_json(indent=2)}")

    # 测试用例 2: 需要更多搜索的搜索结果
    test_user_query_2 = "关于量子计算的最新研究。"
    test_search_results_2 = SearchOutput(results=[
        SearchResult(title="量子计算基础", url="http://example.com/quantum-basics", content="介绍了量子计算的基本原理，但没有提及最新研究。"),
        SearchResult(title="量子力学入门", url="http://example.com/quantum-intro", content="量子力学理论，与量子计算研究进展无关。")
    ])
    print(f"\n测试查询 2: {test_user_query_2}")
    print(f"模拟搜索结果 2:\n{test_search_results_2.model_dump_json(indent=2)}")
    output_2 = critique_runnable.invoke({"user_query": test_user_query_2, "search_results": test_search_results_2.model_dump_json()})
    print(f"输出 2:\n{output_2.model_dump_json(indent=2)}")

    # 测试用例 3: 需要澄清的原始查询
    test_user_query_3 = "帮我了解一下历史。"
    test_search_results_3 = SearchOutput(results=[]) # 假设没有搜索结果或结果不相关
    print(f"\n测试查询 3: {test_user_query_3}")
    print(f"模拟搜索结果 3:\n{test_search_results_3.model_dump_json(indent=2)}")
    output_3 = critique_runnable.invoke({"user_query": test_user_query_3, "search_results": test_search_results_3.model_dump_json()})
    print(f"输出 3:\n{output_3.model_dump_json(indent=2)}")
