import os

from langgraph.graph import StateGraph,END
from core.shared_state import ResearchState
from agents.planner_agent import call_planner_agent
from agents.search_agent import call_search_agent
from agents.critique_agent import call_critique_agent
from agents.summarizer_agent import call_summarizer_agent

def ask_user_for_clarification(state: ResearchState) -> ResearchState:
    """
    LangGraph节点函数
    向用户提出由上一个节点生成的、具体的澄清问题，并等待用户输入
    :param state:
    :return:
    """
    print("---向用户提出澄清问题---")
    # 从state中获取由上一个智能体生成的具体问题
    question = state.get("clarification_question")
    # 如果问题不存在，才使用一个通用的备选问题
    if not question:
        question = "我需要更多信息才能继续，您能提供更多细节吗？"

    # 想用户提问并获取输入
    print(f"智能体提问：{question}")
    user_input = input("你的回答：")
    # 把用户的回答更新到state中，重新规划
    state["user_query"] = f"原始查询：'{state['user_query']}'.用户补充说明 '{user_input}'"
    # 清空旧评估结果和问题，准备重新开始
    state["critique_decision"] = ""
    state["clarification_question"] = ""

    print("---已接收用户输入，准备重新规划---")

    return state

def update_next_query(state: ResearchState) -> ResearchState:
    """
    LangGraph节点函数
    更新current_search_query 为 research_plan中的下一个查询
    :param state:
    :return:
    """
    print("---更新当前搜索查询---")
    # 获取当前研究计划和当前查询
    research_plan = state.get("research_plan",[])
    current_query = state.get("current_search_query","")

    # 找到当前查询在计划中的索引
    try:
        current_index = research_plan.index(current_query)
    except ValueError:
        # 如果当前查询不在计划中，则默认从第一个开始
        current_index = -1

    # 确定下一个查询
    if current_index != -1 and current_index + 1 < len(research_plan):
        # 如果还有下一个查询
        next_query = research_plan[current_index + 1]
        state["current_search_query"] = next_query
        print(f"已更新当前搜索查询为：{next_query}")
    else:
        # 如果已经是最后一个查询，或者计划为空
        print("研究计划中所有的查询都已经执行完毕")
        state["critique_decision"] = "sufficient"

    return state

# 这个函数将作为条件边的 “condition_function”
def should_continue(state: ResearchState) -> str:
    """
    根据评估智能体的决策，决定下一步的走向
    :param state:
    :return:
    """
    print("---评估决策---")
    decision = state["critique_decision"]
    print(f"决策是：{decision}")

    if decision == "sufficient":
        # 搜索结果足够，可以进行总结
        return "summarize"
    elif decision == "needs_more_search":
        # 需要更多搜索
        return "needs_more_search"
    elif decision == "needs_clarification":
        # 需要用户澄清，这里我们先简单的结束流程，在更复杂的应用中，可以添加一个与用户交互的节点
        return "ask_user" #  END 是 LangGraph 提供的一个特殊值。当条件函数返回 END，或者 add_edge 的目标是 END 时，表示这个分支的流程执行结束。
    else: # 包括 “initial_plan_ready”
        # 初始计划已生成，直接去搜索
        return "search"

# 初始化 StateGraph 并告诉它我们的状态对象是ResearchState
workflow = StateGraph(ResearchState)

# 使用add_node 将我们所有节点函数添加到图中
print("---添加节点到图中---")
workflow.add_node("planner", call_planner_agent)
workflow.add_node("search", call_search_agent)
workflow.add_node("critique", call_critique_agent)
workflow.add_node("summarize", call_summarizer_agent)
workflow.add_node("ask_user", ask_user_for_clarification)
workflow.add_node("update_query", update_next_query)

# 设置入口点
workflow.set_entry_point("planner")

# 添加无条件边
#  - 搜索（search）之后，总是进行评估（critique）
#  - 总结（summarize）之后，流程结束（END）
print("---添加无条件边---")
workflow.add_edge("search", "critique")
workflow.add_edge("summarize", END)
workflow.add_edge("ask_user","planner")
workflow.add_edge("update_query", "search")

# 添加条件边
#  - 从 planner 节点开始，根据should_continue 函数的决策进行跳转
#  - 从 critique 节点开始，也根据 should_continue 函数的决策进行跳转
print("---添加条件边---")
workflow.add_conditional_edges(
    "planner",
    should_continue,
    {
        "search":"search",
        "ask_user":"ask_user"
    }
)
workflow.add_conditional_edges(
    "critique",
    should_continue,
    {
        "summarize":"summarize",
        "needs_more_search":"update_query",
        "ask_user":"ask_user"
    }
)

# 编译图，生成可执行的app
print("---编译工作流---")
app = workflow.compile()
print("工作流编译完成！")

def main():
    """
    项目主入口函数。
    """
    # 1. 加载环境变量
    from dotenv import load_dotenv
    load_dotenv()
    # 2. 检查关键环境变量
    langchain_api_key = os.getenv("LANGCHAIN_API_KEY")
    tavily_api_key = os.getenv("TAVILY_API_KEY")
    if not langchain_api_key or not tavily_api_key:
        print("错误：请确保 .env 文件中已正确设置 LANGCHAIN_API_KEY 和 TAVILY_API_KEY")
        return # 在函数内部使用 return 是正确的|
    os.environ["LANGCHAIN_API_KEY"] = langchain_api_key
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["TAVILY_API_KEY"] = tavily_api_key
    print("环境变量加载成功！")
    print("---开始执行工作流---")
    # 3. 定义输入并运行工作流
    inputs = {
        "user_query": "告诉我2025年ai开发领域的新突破。"
    }
    for output in app.stream(inputs):
        for key,value in output.items():
            print(f"节点 ‘{key}’ 的输出")
            print("----")
            print(f" -User Query : {value.get('user_query','')}")
            print(f" -Research Plan: {value.get('research_plan','')}")
            print(f" - Current Search Query: {value.get('current_search_query')}")
            print(f" - Critique Decision: {value.get('critique_decision')}")
            print(f" - Final Summary: {value.get('final_summary')}")
            print("----")
    # 4. 打印结构图
    graph_structure = app.get_graph()
    print("\n--- LangGraph 结构可视化 ---")
    graph_structure.print_ascii()
# 通过调用 main() 函数来启动程序

if __name__ == "__main__":
    main()
