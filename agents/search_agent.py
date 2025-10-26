# D:\PythonProject\PythonProject\agents\search_agent.py

import os
from typing import List, Dict, Any

from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field
from langchain_community.tools.tavily_search import TavilySearchResults
from core.shared_state import ResearchState

# 从环境变量中读取 Tavily API key
tavily_api_key = os.getenv("TAVILY_API_KEY")
if not tavily_api_key:
    raise ValueError("TAVILY_API_KEY 环境变量未在 .env 文件中设置！")
os.environ["TAVILY_API_KEY"] = tavily_api_key

# 初始化 Tavily 搜索工具
# max_results 限制返回结果的数量，以避免过长的输出
tavily_tool = TavilySearchResults(max_results=3)

# 定义搜索结果的 Pydantic 输出结构
class SearchResult(BaseModel):
    title: str = Field(description="搜索结果的标题。")
    url: str = Field(description="搜索结果的 URL。")
    content: str = Field(description="搜索结果的摘要或内容片段。")

class SearchOutput(BaseModel):
    results: List[SearchResult] = Field(description="搜索结果列表。")

# 辅助函数：将 Tavily 工具的原始输出解析为 SearchOutput Pydantic 模型
def _parse_tavily_results(tavily_output: List[Dict[str, Any]]) -> SearchOutput:
    results = []
    for item in tavily_output:
        results.append(SearchResult(
            title=item.get("title", ""),
            url=item.get("url", ""),
            content=item.get("content", "")
        ))
    return SearchOutput(results=results)

# 搜索智能体的 LangChain Runnable
# 它接收一个字符串查询，通过 Tavily 工具获取结果，然后解析为 SearchOutput Pydantic 模型
search_runnable: Runnable[str, SearchOutput] = tavily_tool | _parse_tavily_results

# 定义langGraph节点函数
def call_search_agent(state: ResearchState) -> ResearchState:
    """
    LangGraph节点函数
    调用搜索智能体，根据规划智能体的信息执行单次搜索，并更新ResearchState
    :param state:
    :return:
    """
    print("---调用搜索智能体---")
    # 从当前节点中获取搜索信息
    current_query = state.get("current_search_query")
    if not current_query:
        current_query = state.get("user_query", "")

    print(f"正在执行搜索：{current_query}")
    if not current_query:
        print("没有搜索信息，请检查输入！")
        return state
    search_output = search_runnable.invoke(current_query)
    if "raw_search_results" not in state or not state["raw_search_results"]:
        state["raw_search_results"] = []
    state["raw_search_results"].append(search_output.model_dump())
    print(f"搜索结果：\n{search_output.model_dump_json(indent=2)}")
    return state


if __name__ == "__main__":
    print("---测试搜索智能体---")

    # 测试用例 1: 明确的搜索查询
    test_query_1 = "2024 年人工智能的最新进展"
    print(f"\n测试查询 1: {test_query_1}")
    output_1 = search_runnable.invoke(test_query_1)
    print(f"输出 1:\n{output_1.model_dump_json(indent=2)}")

    # 测试用例 2: 另一个搜索查询
    test_query_2 = "LangGraph 和 LangSmith 的区别"
    print(f"\n测试查询 2: {test_query_2}")
    output_2 = search_runnable.invoke(test_query_2)
    print(f"输出 2:\n{output_2.model_dump_json(indent=2)}")
