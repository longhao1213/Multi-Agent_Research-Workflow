# D:\PythonProject\PythonProject\agents\summarizer_agent.py
import json
import os
from typing import List, Dict, Any

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langchain_core.runnables import Runnable
from langchain_core.output_parsers import StrOutputParser # 用于解析 LLM 的纯文本输出

from core.llm import get_default_llm
from agents.search_agent import SearchOutput # 导入 SearchOutput 用于提示词中的类型提示
from core.shared_state import ResearchState

llm = get_default_llm()

# 定义总结智能体的输出结构
class SummarizerOutput(BaseModel):
    summary: str = Field(description="根据搜索结果生成的综合性研究总结。 সন")

# 定义总结智能体的提示模板
summarizer_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", """你是一个专业的总结者，负责根据提供的搜索结果和原始查询生成一份全面且简洁的研究总结。

原始研究查询："{user_query}"
搜索结果：
{search_results}

请根据以上信息，生成一份综合性的研究总结。总结应清晰、准确，并涵盖搜索结果中的关键信息。

总结：
"""),
        ("human", "请生成总结：\n原始查询: {user_query}\n搜索结果: {search_results}"),
    ]
)

# 辅助函数：将 LLM 的纯文本输出包装到 SummarizerOutput Pydantic 模型中
def _parse_summary_output(summary_text: str) -> SummarizerOutput:
    return SummarizerOutput(summary=summary_text)

# 创建总结智能体的 LangChain Runnable
# 它接收一个字典输入，通过提示词和 LLM 生成纯文本总结，然后通过辅助函数包装成 Pydantic 模型
summarizer_runnable: Runnable[Dict[str, Any], SummarizerOutput] = summarizer_prompt | llm | StrOutputParser() | _parse_summary_output

# 总结智能体的LangGraph节点函数
def call_summarizer_agent(state: ResearchState) -> ResearchState:
    """
    LangGraph节点函数
    调用总结智能体，根据搜索结果和原始查询生成一份总结，并更新ResearchState
    :param state:
    :return:
    """
    print("---调用总结智能体---")

    # 从state 读取所需信息
    user_query = state["user_query"]
    raw_search_result = state["raw_search_results"]

    # 格式化搜索结果
    search_results_str = json.dumps(raw_search_result, indent=2,ensure_ascii=False)

    # 调用总结智能体
    summarizer_output = summarizer_runnable.invoke({
        "user_query": user_query,
        "search_results": search_results_str
    })

    # 根据总结结果，更新state
    state["final_summary"] = summarizer_output.summary
    print("总结生成完成！")
    return  state

if __name__ == "__main__":
    print("---测试总结智能体---")

    # 模拟用户查询和搜索结果
    from agents.search_agent import SearchOutput, SearchResult

    test_user_query = "总结 2024 年人工智能的最新进展。"
    test_search_results = SearchOutput(results=[
        SearchResult(title="AI 2024 年十大突破", url="http://example.com/ai-breakthroughs", content="详细介绍了2024年AI在各个领域的最新技术突破和应用，包括多模态AI、具身智能、AI在医疗和科学领域的应用。 সন"),
        SearchResult(title="生成式AI的未来", url="http://example.com/generative-ai", content="探讨了2024年生成式AI的发展趋势和挑战，强调了模型规模、数据效率和伦理治理的重要性。 সন"),
        SearchResult(title="AI伦理与安全", url="http://example.com/ai-ethics", content="讨论了2024年AI发展中面临的伦理问题，如偏见、隐私和安全性，以及如何通过监管和技术手段应对。 সন")
    ])

    print(f"\n测试查询: {test_user_query}")
    print(f"模拟搜索结果:\n{test_search_results.model_dump_json(indent=2)}")

    output = summarizer_runnable.invoke({
        "user_query": test_user_query,
        "search_results": test_search_results.model_dump_json()
    })
    print(f"输出:\n{output.model_dump_json(indent=2)}")
