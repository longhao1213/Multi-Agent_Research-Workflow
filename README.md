# 多智能体研究工作流 (Multi-Agent Research Workflow)

这是一个基于 LangChain 和 LangGraph 构建的复杂多智能体研究工作流项目。该项目模拟一个由多个专业智能体组成的研究团队，它们协同工作，以完成用户提出的研究请求。

## 功能

- **自动化研究流程**: 用户只需提出一个研究主题，工作流即可自动进行任务分解、信息检索、结果评估和内容总结。
- **多智能体协作**: 项目包含四个核心智能体，每个智能体都有明确的职责：
  - **规划智能体 (Planner Agent)**: 分析用户请求，并将其分解为可执行的研究计划。
  - **搜索智能体 (Search Agent)**: 根据计划，使用 Tavily API 执行网络搜索。
  - **评估智能体 (Critique Agent)**: 评估搜索结果的质量和相关性，并决定下一步行动（继续搜索、总结或向用户提问）。
  - **总结智能体 (Summarizer Agent)**: 将经过验证的搜索结果综合成一份全面的研究报告。
- **人机协作 (Human-in-the-Loop)**: 当智能体遇到模糊不清的请求时，它会主动向用户提出具体的澄清问题，并根据用户的回答调整研究方向。
- **状态驱动的循环与决策**: 使用 LangGraph 构建复杂的状态机，实现了智能的决策分支和健康的“搜索-评估-再搜索”循环。
- **可观测性**: 完全集成了 LangSmith，可以对工作流的每一步进行可视化追踪、监控和调试。
- **API 服务化**: 通过 LangServe 将整个工作流部署为一个 FastAPI 应用，提供了标准的 API 接口和交互式的 Playground。

## 技术栈

- **核心框架**: LangChain, LangGraph
- **LLM (本地)**: Ollama (本项目使用 `PetrosStav/gemma3-tools:12b`)
- **搜索工具**: Tavily Search API
- **可观测性**: LangSmith
- **API 服务**: LangServe, FastAPI, Uvicorn
- **配置管理**: `python-dotenv`

## 安装

1.  **克隆项目**
    ```bash
    git clone <your-repository-url>
    cd <your-project-directory>
    ```

2.  **创建并激活虚拟环境** (推荐)
    ```bash
    python -m venv .venv
    # Windows
    .venv\Scripts\activate
    # macOS/Linux
    source .venv/bin/activate
    ```

3.  **安装依赖**
    根据 `requirements.txt` 文件安装所有必要的 Python 包。
    ```bash
    pip install -r requirements.txt
    ```

## 配置

1.  **创建 `.env` 文件**
    项目通过 `.env` 文件管理 API Keys 和配置。请复制 `.env.example` 文件来创建您自己的 `.env` 文件。
    ```bash
    # Windows
    copy .env.example .env
    # macOS/Linux
    cp .env.example .env
    ```

2.  **填写 API Keys**
    打开您刚刚创建的 `.env` 文件，并填入您的个人 API Keys。
    ```dotenv
    # .env

    # LangSmith 配置
    LANGCHAIN_TRACING_V2="true"
    LANGCHAIN_API_KEY="YOUR_LANGSMITH_API_KEY_HERE"

    # Tavily API 配置
    TAVILY_API_KEY="YOUR_TAVILY_API_KEY_HERE"
    ```

## 运行

### 作为 API 服务运行 (推荐用于开发)

本项目通过 LangServe 部署为一个 API 服务，并支持热重载，方便开发和调试。

在项目根目录运行以下命令：

```bash
uvicorn server:app --reload
```

服务启动后：
- **API 文档**: 访问 `http://localhost:8000/docs`
- **Playground**: 访问 `http://localhost:8000/research-agent/playground/`

### 作为独立脚本运行 (用于快速测试)

您也可以直接运行 `research_workflow.py` 文件来在终端中测试整个工作流。

```bash
python research_workflow.py
```
