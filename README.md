# ScholarRAG

## 项目简介

本项目针对科研场景下文献获取繁琐与阅读效率低下的问题，开发了一套自动化的学术文献分析与问答系统。传统 RAG 系统在处理学术 PDF 时，常因双栏排版、跨页表格及复杂公式导致文本结构破坏与检索准确率衰减。为此，本项目引入多智能体（Multi-Agent）架构作为任务调度中枢，结合视觉文档解析与混合检索技术，实现了文献定向检索、自动下载建库及智能问答的完整工作流闭环，有效提升了系统的知识召回率与问答可靠性。

## 主要功能

- **多智能体架构**：基于 LangGraph 的多智能体系统，支持任务规划和自动路由
  - Planner 节点：分解复杂任务为可执行工作流
  - Supervisor 节点：LLM + 规则混合路由决策
  - Worker 节点：Searcher（检索）、Ingester（入库）、Reader（问答）
- **分层记忆系统** ⭐ NEW：三层记忆架构支持长对话上下文管理
  - 短期记忆：最近未摘要的对话（完整保留）
  - 中期记忆：最近的对话摘要（最多 3 条）
  - 长期记忆：关键事实永久保留（最多 20 条，每条≤100 字）
  - 自动摘要：每 5 轮对话触发 LLM 生成摘要 + 提取关键事实
  - 持久化存储：pickle 格式保存到 memory_cache.pkl
- **混合检索**：结合向量检索和 BM25 关键词检索，提升检索准确率
  - 向量检索：QLoRA 微调的 BGE-M3 模型（1024 维）
  - BM25 关键词检索：jieba 分词 + Rank-BM25
  - RRF 融合：倒数秩融合算法（k=60）
  - 重排序：SiliconFlow BGE-Reranker API
- **文献自动下载与入库**：支持从 Arxiv 自动下载论文并解析入库
  - 批量下载：支持 URL 列表和本地 PDF 路径
  - 结构化解析：MinerU GPU 加速解析（Markdown 输出）
  - 视觉增强：Qwen2-VL 图表转 Markdown 表格
- **智能问答**：基于检索结果生成准确的学术回答，支持引文溯源
  - 语义缓存：相似度阈值 0.95，命中则毫秒级响应
  - 上下文增强：加载分层记忆提升长对话连贯性
  - 引用标注：每个回答附带源文献片段
- **Web UI 界面**：提供友好的用户交互界面（Streamlit）
- **RESTful API**：支持程序化调用（FastAPI）
- **MCP 工具集** ⭐ NEW：标准化的 Model Context Protocol 接口

## 技术栈

- **核心框架**：LangChain, LangGraph
- **大语言模型**：Qwen2.5-72B-Instruct（问答生成）, Qwen2.5-14B-Instruct（任务规划）, Qwen2.5-7B-Instruct（路由决策）
- **嵌入模型**：BAAI/bge-m3 (QLoRA 微调，4-bit 量化)
- **向量数据库**：Qdrant（本地持久化，COSINE 相似度）
- **文档解析**：MinerU（GPU 结构化解析）, Qwen2-VL（图表理解）
- **重排序服务**：SiliconFlow BGE-Reranker API
- **Web 框架**：Streamlit（UI）, FastAPI（后端）
- **开发语言**：Python 3.10+

## 快速开始

### 环境要求

- Python 3.10 或更高版本
- 至少 16GB 内存（推荐 32GB+，用于加载大模型）
- GPU 支持（推荐，NVIDIA 显卡 8GB+ VRAM，用于 MinerU 解析和模型推理）
- CUDA 11.7+（如果使用 GPU 加速）

### 安装步骤

1. **克隆项目**
   ```bash
   git clone <repository-url>
   cd ScholarRAG-main
   ```

2. **配置环境变量**
   ```bash
   # 复制环境变量模板
   cp .env.example .env
   
   # 编辑 .env 文件，填入您的 API 密钥和配置
   # 主要需要配置：
   # - OPENAI_API_KEY：OpenAI API 密钥（用于调用 Qwen 系列模型）
   # - QDRANT_API_KEY：Qdrant 数据库密钥（如果使用远程 Qdrant）
   ```

3. **启动服务**
   
   **Windows 用户**：
   ```bash
   start.bat
   ```
   
   **Linux/Mac 用户**：
   ```bash
   chmod +x start.sh
   ./start.sh
   ```

4. **选择启动模式**
   - 模式 1：启动 Web UI (Streamlit) - 访问 http://localhost:8501
   - 模式 2：启动 API 服务 (FastAPI) - 访问 http://localhost:8000/docs
   - 模式 3：启动多智能体系统 (命令行) - 直接运行 `python core/multi_agent_core.py`
   - 模式 4：启动 MCP 服务器 ⭐ NEW - 运行 `python mcp_server.py`

## 详细配置

### 环境变量说明

- `OPENAI_API_KEY`：OpenAI API 密钥，用于调用大语言模型（Qwen 系列）
- `OPENAI_API_BASE`：API 基础地址（默认：https://api.siliconflow.cn/v1）
- `QDRANT_HOST`：Qdrant 数据库主机地址（默认：localhost）
- `QDRANT_PORT`：Qdrant 数据库端口（默认：6333）
- `EMBEDDING_MODEL`：嵌入模型名称（默认：BAAI/bge-m3）
- `LLM_MODEL`：大语言模型名称（默认：Qwen/Qwen2.5-72B-Instruct）
- `TOP_K_RETRIEVAL`：检索返回的文档数量（默认：12）
- `TOP_K_RERANK`：重排序后返回的文档数量（默认：5）
- `MEMORY_SUMMARY_INTERVAL`：记忆摘要生成间隔轮次（默认：5）⭐ NEW
- `MEMORY_MAX_FACT_LENGTH`：关键事实最大长度（默认：100 字符）⭐ NEW

### 手动安装依赖

如果启动脚本无法正常工作，可以手动安装依赖：

```bash
# 创建虚拟环境
python -m venv .venv

# 激活虚拟环境
# Windows
.venv\Scripts\activate
# Linux/Mac
source .venv/bin/activate

# 安装依赖
pip install -r requirements.txt
```

## 使用指南

### Web UI 使用

1. 启动 Web UI 服务
2. 在浏览器中访问 http://localhost:8501
3. 在输入框中输入您的查询，支持以下指令：
   - `找 5 篇关于深度学习的论文并总结`
   - `下载这个 PDF 然后回答问题：https://arxiv.org/abs/2301.00001`
   - `总结 D:\papers 下的文献内容`
   - `对比这 3 篇论文的异同`（需先检索或入库）⭐ NEW
   - `预测 Transformer 领域的研究趋势`（需先检索足够文献）⭐ NEW

### API 使用

```bash
# 发送 POST 请求到 API
curl -X POST "http://localhost:8000/api/v1/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "深度学习的最新进展",
    "paper_id": "optional_paper_id",
    "require_citation": true
  }'
```

### MCP 工具使用 ⭐ NEW

如果你在使用支持 MCP 的客户端（如 Claude Desktop），可以配置 ScholarRAG 作为工具提供者：

```json
{
  "mcpServers": {
    "scholar-rag": {
      "command": "python",
      "args": ["path/to/ScholarRAG-main/mcp_server.py"]
    }
  }
}
```

然后在对话中直接使用工具：
- "帮我下载这篇论文并总结核心方法：[PDF 链接]"
- "搜索 Arxiv 上关于 GraphRAG 的最新研究"
- "我的知识库里有哪些关于注意力机制的论文？"

## 项目结构

```
ScholarRAG-main/
├── core/                      # 核心模块
│   ├── agent_graph.py         # 单智能体实现（RAG 引擎）
│   ├── multi_agent_core.py    # 多智能体系统（主入口）
│   ├── memory_manager.py      # 分层记忆管理器 ⭐ NEW
│   ├── hybrid_retriever.py    # 混合检索引擎
│   ├── arxiv_searcher.py      # Arxiv 搜索器
│   ├── document_parser.py     # 文档解析器（MinerU + VLM）
│   └── reranker.py            # 重排序器
├── services/                  # 服务层
│   └── document_processor.py  # 文档处理服务
├── db/                        # 数据库相关
│   └── qdrant_manager.py      # Qdrant 管理器
├── main.py                    # API 服务入口
├── web_ui.py                  # Web UI 入口
├── mcp_server.py              # MCP 服务器 ⭐ NEW
├── test_memory.py             # 记忆系统测试脚本 ⭐ NEW
├── train_embedding.py         # 嵌入模型微调脚本
├── requirements.txt           # 项目依赖
├── .env                       # 环境变量配置
├── start.bat                  # Windows 启动脚本
└── start.sh                   # Linux/Mac 启动脚本
```

## 开发指南

### 运行测试

```bash
# 单元测试
pytest tests/

# 记忆系统专项测试 ⭐ NEW
python test_memory.py

# API 集成测试
pytest tests/test_api_integration.py
```

### 代码格式化

```bash
black .
isort .
```

### 类型检查

```bash
mypy .
```

### 添加新的专家节点 ⭐ NEW

参考以下步骤：

1. 在 `multi_agent_core.py` 中定义新的节点函数：
```python
def analyzer_agent(state: AgentState):
    """文献对比分析节点"""
    user_msg = _extract_user_message(state)
    # ... 实现分析逻辑 ...
    return _update_execution_state(state, "Analyzer", result_message)
```

2. 在 `supervisor_agent` 的路由逻辑中添加新节点：
```python
for v in ["Searcher", "Ingester", "Reader", "Analyzer"]:  # 新增
    if v.lower() in next_agent.lower():
        final_agent = v
```

3. 在 `build_multi_agent_system` 中注册节点：
```python
workflow.add_node("Analyzer", analyzer_agent)
workflow.add_edge("Analyzer", "Supervisor")
```

4. 更新 `planner_agent` 的 prompt，添加新节点的说明和示例

## 常见问题

1. **模型下载失败**：请检查网络连接，或使用国内镜像源
2. **内存不足**：建议使用 GPU 加速，或减小模型大小
3. **Qdrant 连接失败**：请确保 Qdrant 服务已启动，或使用内存模式
4. **API 密钥错误**：请检查 .env 文件中的 API 密钥配置

## 许可证

MIT License

## 贡献

欢迎提交 Issue 和 Pull Request！
