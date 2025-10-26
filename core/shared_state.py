from typing import List,TypedDict,Optional
from langchain_core.messages import BaseMessage
"""
定义langGraph的共享状态

这个TypeDict（类型字典）将作为在整个多智能体工作流中传递和修改的中央数据结构
每个智能体节点都会接收这个状态，根据其任务读取、处理，并更新其中的相关字段，然后将更新后的状态传递给下一个节点
"""

class ResearchState(TypedDict):
    """
    承载多智能体研究工作流中的所有共享数据
    """
    # 存储用户最初提交的请求，例如："总结 2024 年人工智能的最新进展。" 由用户发起，被规划智能体读取
    user_query: str
    # 由规划智能体生成，包含根据用户查询分解出的子问题或者搜索方向，例如：["2024 年人工智能的重大突破", "2024 年新人工智能模型的影响"]。 主要由规划智能体写入，搜索智能体和评估智能体可能会参与
    research_plan: List[str]
    # 存储当前正在由搜索智能体执行的具体查询类容，例如："2024 年人工智能的重大突破"。 由规划智能体或者评估智能体根据 research_plan设置
    current_search_query: str
    # 存储原始搜索智能体返回的（未处理）搜索结果，通常是json字符串列表，代表了一次或多次搜索结果，每次搜索后，新的结果可以追加到这里，形成一个累计的搜索历史
    raw_search_results: List[dict]
    # 存储评估智能体或者其他节点做出的决策，这也是控制langgraph流程的关键字段，可选值包括："initial_plan_ready", "sufficient", "needs_more_search", "needs_clarification"。 由规划智能体或者评估智能体写入，供langgraph的条件判断使用
    critique_decision: str
    # 可选字段 如果评估智能体（或规划智能体）决定需要用户澄清，则存储需要问用户的问题，如果不需要则为None或者空字符串，由规划智能体或者评估智能体写入，在用户交互节点中显示给用户
    clarification_question: Optional[str]
    # 由总结智能体生成，存储最终的研究总结，由总结智能体写入，是整个工作流的最终输出之一
    final_summary: str
    # 存储与用户的对话历史，用于多轮交互的上下文，`BaseMessage` 是 LangChain 中通用消息类型的基类，可以是 `HumanMessage`, `AIMessage` 等，可以在用户交互节点和输出节点中进行更新和读取
    chat_history: List[BaseMessage]