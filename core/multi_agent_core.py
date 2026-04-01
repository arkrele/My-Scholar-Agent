import os
import re
import warnings
from typing import TypedDict, Annotated, Sequence, Literal, List
import operator
import json

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

warnings.filterwarnings("ignore", category=UserWarning, module="pydantic")
load_dotenv()

# ==========================================
# 1. 引擎初始化
# ==========================================
# 路由决策采用轻量化模型以优化响应延迟
LLM_SUPERVISOR = ChatOpenAI(model="Qwen/Qwen2.5-7B-Instruct", temperature=0.1)
LLM_PLANNER = ChatOpenAI(model="Qwen/Qwen2.5-14B-Instruct", temperature=0.3)

from core.arxiv_searcher import ArxivSearcher, parse_cn_num
from core.hybrid_retriever import HybridRetrieverEngine
from core.agent_graph import ScholarAgent
from services.document_processor import process_documents
from core.memory_manager import (
    get_memory_manager,
    init_memory,
    load_hierarchical_context,
    get_memory_statistics
)

# 实例化全局核心引擎
hybrid_engine = HybridRetrieverEngine()
scholar_agent = ScholarAgent(hybrid_engine)

# 初始化全局记忆管理器 (在模块加载时自动初始化)
init_memory(summary_interval=5, max_fact_length=100, cache_file="memory_cache.pkl")
print("[Memory] 分层记忆管理器初始化完成")

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]
    next: str 
    workflow_plan: str
    workflow_steps: List[str]
    current_step: int
    executed_nodes: List[str]

# ==========================================
# 2. 专家执行节点 (Worker Nodes)
# ==========================================

def _extract_user_message(state: AgentState) -> str:
    """从状态中提取最新的用户消息。
    
    Args:
        state: 当前智能体状态
        
    Returns:
        最新用户消息的文本内容，如果没有用户消息则返回空字符串
    """
    human_messages = [m for m in state["messages"] if isinstance(m, HumanMessage)]
    return human_messages[-1].content if human_messages else ""

def _update_execution_state(state: AgentState, node_name: str, result_message: str) -> dict:
    """统一更新执行记录和步骤计数。
    
    Args:
        state: 当前智能体状态
        node_name: 执行的节点名称（如"Searcher"、"Ingester"等）
        result_message: 节点执行结果消息
        
    Returns:
        包含更新后状态信息的字典
    """
    executed_nodes = state.get("executed_nodes", [])
    executed_nodes.append(node_name)
    
    return {
        "messages": [AIMessage(content=result_message, name=node_name)],
        "executed_nodes": executed_nodes,
        "current_step": state.get("current_step", 0) + 1
    }

def searcher_agent(state: AgentState):
    """在线文献检索节点。"""
    print("[Worker] Searcher: 正在执行 Arxiv 平台检索...")
    
    user_msg = _extract_user_message(state)
    desired_count = 3 
    match = re.search(r'(\d+|一 | 两 | 二 | 三 | 四 | 五 | 六 | 七 | 八 | 九 | 十)\s*(?:篇 | 个 | 条 |papers?)', user_msg, re.IGNORECASE)
    if match:
        desired_count = min(parse_cn_num(match.group(1)), 15)
    
    try:
        searcher = ArxivSearcher()
        result = searcher.search_papers(user_msg, max_results=desired_count) 
    except Exception as e:
        result = f"检索任务异常：{e}"
    
    result_message = f"[Search Result]:\n{result}"
    
    # 【新增】记录对话到记忆
    memory_mgr = get_memory_manager()
    memory_mgr.add_messages([HumanMessage(content=user_msg), AIMessage(content=result_message)])
    memory_mgr.maybe_summarize()
    
    return _update_execution_state(state, "Searcher", result_message)

def ingester_agent(state: AgentState):
    """文献下载与入库解析节点。"""
    print("[Worker] Ingester: 启动文档入库流水线...")
    
    user_msg = _extract_user_message(state)
    global hybrid_engine
    
    # 调用外部服务函数处理文档
    success_list, bg_list, fail_list = process_documents(user_msg, hybrid_engine)

    report = "入库流水线处理报告:\n"
    if success_list: report += f"- 成功处理：{len(success_list)} 篇\n"
    if bg_list: report += f"- 后台解析中：{len(bg_list)} 篇\n"
    if fail_list: report += f"- 处理失败：{len(fail_list)} 篇"
    
    result_message = f"[Ingest Result]:\n{report}"
    
    # 【新增】记录对话到记忆
    memory_mgr = get_memory_manager()
    memory_mgr.add_messages([HumanMessage(content=user_msg), AIMessage(content=result_message)])
    memory_mgr.maybe_summarize()
        
    return _update_execution_state(state, "Ingester", result_message)

def reader_agent(state: AgentState):
    """语义检索与问答节点。"""
    print("[Worker] Reader: 执行 RAG 语义检索问答...")
    user_msg = _extract_user_message(state)
    
    # 【新增】加载分层上下文增强检索
    hierarchical_context = load_hierarchical_context()
    contextual_query = f"Historical Context: {hierarchical_context}\n\nCurrent Query: {user_msg}"
    
    try:
        # 使用全局单例问答引擎
        result = scholar_agent.ask(contextual_query, paper_id=None)
    except Exception as e:
        result = f"问答节点执行异常：{e}"
    
    result_message = f"[Analysis Result]:\n{result}"
    
    # 【新增】记录对话到记忆
    memory_mgr = get_memory_manager()
    memory_mgr.add_messages([HumanMessage(content=user_msg), AIMessage(content=result_message)])
    memory_mgr.maybe_summarize()
    
    return _update_execution_state(state, "Reader", result_message)

# ==========================================
# 3. 路由中心 (Supervisor Node)
# ==========================================

def supervisor_agent(state: AgentState):
    """执行流调度与决策中枢（支持工作流跟踪）。"""
    print("[Supervisor] 正在执行任务路由决策...")
    
    workflow_steps = state.get("workflow_steps", [])
    current_step = state.get("current_step", 0)
    executed_nodes = state.get("executed_nodes", [])
    workflow_plan = state.get("workflow_plan", "")
    
    # 如果已有规划好的工作流，按步骤执行
    if workflow_steps and current_step < len(workflow_steps):
        next_node = workflow_steps[current_step]
        print(f"[Supervisor] 按计划执行步骤 {current_step + 1}/{len(workflow_steps)}: {next_node}")
        return {
            "next": next_node, 
            "workflow_steps": workflow_steps, 
            "current_step": current_step, 
            "executed_nodes": executed_nodes,
            "workflow_plan": workflow_plan
        }
    
    # 检查工作流是否完成
    if workflow_steps and current_step >= len(workflow_steps):
        print(f"[Supervisor] 工作流已完成所有 {len(workflow_steps)} 个步骤，终结 (FINISH)。")
        # 将本轮对话添加到记忆中并检查是否需要摘要
        memory_mgr = get_memory_manager()
        memory_mgr.maybe_summarize()
        return {
            "next": "FINISH", 
            "workflow_steps": workflow_steps, 
            "current_step": current_step, 
            "executed_nodes": executed_nodes,
            "workflow_plan": workflow_plan
        }
    
    # 无预设工作流时，使用传统 LLM 路由
    user_msg = _extract_user_message(state)
    if not user_msg:
        return {
            "next": "FINISH", 
            "workflow_steps": [], 
            "current_step": 0, 
            "executed_nodes": [],
            "workflow_plan": ""
        }
    
    # 【新增】加载分层上下文
    hierarchical_context = load_hierarchical_context()
    
    system_prompt = SystemMessage(content=(
        "You are an academic workflow coordinator.\n"
        "Expert Nodes: [Searcher, Ingester, Reader].\n\n"
        "ROUTING LOGIC:\n"
        "1. Literature Search / Arxiv Query -> Searcher.\n"
        "2. PDF Download / Knowledge Ingestion -> Ingester.\n"
        "3. Semantic Q&A / Summarization -> Reader.\n"
        "Output the expert node name directly.\n\n"
        f"Historical Context:\n{hierarchical_context}\n"
    ))
    
    # 【优化】使用分层记忆替代原有的滑动窗口截断机制
    # 仅需传递最近的原始消息用于即时上下文，完整历史已在 hierarchical_context 中
    recent_context = state["messages"][-2:]  # 仅保留最近 2 条消息
    
    response = LLM_SUPERVISOR.invoke([system_prompt] + recent_context)
    next_agent = response.content.strip()
    
    # 模糊匹配容错处理（增强版）
    final_agent = None  # 改为 None，避免默认 FINISH 导致意外终止
    for v in ["Searcher", "Ingester", "Reader"]:
        if v.lower() in next_agent.lower():
            final_agent = v
            break
    
    # 如果未匹配到节点，检查工作流计划
    if final_agent is None:
        workflow_steps = state.get("workflow_steps", [])
        current_step = state.get("current_step", 0)
        
        # 如果有未完成的工作流计划，强制执行下一步
        if workflow_steps and current_step < len(workflow_steps):
            final_agent = workflow_steps[current_step]
            print(f"[Supervisor] LLM 未明确指示，按计划强制执行步骤 {current_step + 1}: {final_agent}")
        else:
            # 无工作计划且 LLM 未明确指示时，才使用 FINISH
            final_agent = "FINISH"
            print(f"[Debug] 未匹配到专家节点。原生回复内容：{next_agent}")
    
    print(f"[Supervisor] 决策结果：{final_agent}")
    return {
        "next": final_agent, 
        "workflow_steps": workflow_steps, 
        "current_step": current_step, 
        "executed_nodes": state.get("executed_nodes", []),
        "workflow_plan": state.get("workflow_plan", "")
    }

def planner_agent(state: AgentState):
    """任务规划节点：解析多步骤指令并生成执行计划。"""
    print("[Planner] 正在分析任务结构并生成执行计划...")
    
    user_msg = _extract_user_message(state)
    
    system_prompt = SystemMessage(content=(
        "You are a workflow planner for academic tasks.\n"
        "Break down complex user requests into sequential steps.\n\n"
        "Available actions:\n"
        "- Searcher: Search papers on Arxiv\n"
        "- Ingester: Download and ingest PDFs\n"
        "- Reader: Answer questions based on retrieved documents\n\n"
        "WORKFLOW EXAMPLES:\n"
        "User: '找 5 篇关于深度学习的论文并总结'\n"
        "Output: {\"steps\": [\"Searcher\", \"Reader\"], \"reasoning\": \"先检索论文，再基于检索结果总结\"}\n\n"
        "User: '下载这个 PDF 然后回答问题'\n"
        "Output: {\"steps\": [\"Ingester\", \"Reader\"], \"reasoning\": \"先入库再问答\"}\n\n"
        "User: '检索后入库，再分析'\n"
        "Output: {\"steps\": [\"Searcher\", \"Ingester\", \"Reader\"], \"reasoning\": \"完整工作流\"}\n\n"
        "For simple single-step tasks, output a list with one element.\n\n"
        "Output format (JSON):\n"
        '{\n  "steps": ["Searcher", "Ingester", "Reader"],\n  "reasoning": "Brief explanation"\n}\n\n'
        "Only output the JSON object, no additional text."
    ))
    
    try:
        response = LLM_PLANNER.invoke([system_prompt, HumanMessage(content=user_msg)])
        
        # 解析 JSON 响应
        response_content = response.content.strip()
        # 清理可能的代码块标记
        if response_content.startswith("```"):
            # 支持 ```json 或 ``` 开头
            if response_content.startswith("```json"):
                response_content = response_content[7:]
            else:
                response_content = response_content[3:]
            if response_content.endswith("```"):
                response_content = response_content[:-3]
            response_content = response_content.strip()
        
        plan = json.loads(response_content)
        workflow_steps = plan.get("steps", [])
        reasoning = plan.get("reasoning", "")
        
        # 验证步骤有效性
        valid_nodes = ["Searcher", "Ingester", "Reader"]
        workflow_steps = [step for step in workflow_steps if step in valid_nodes]
        
        if not workflow_steps:
            print(f"[Planner] 未生成有效步骤，回退到 Supervisor 模式")
            return {
                "next": "Supervisor", 
                "workflow_steps": [], 
                "current_step": 0, 
                "executed_nodes": [],
                "workflow_plan": ""
            }
        
        workflow_plan_str = " → ".join(workflow_steps)
        print(f"[Planner] 生成计划：{workflow_plan_str} | 原因：{reasoning}")
        
        # 返回第一个要执行的节点
        first_node = workflow_steps[0]
        return {
            "next": first_node,
            "workflow_steps": workflow_steps,
            "current_step": 0,
            "executed_nodes": [],
            "workflow_plan": f"计划：{workflow_plan_str} (原因：{reasoning})"
        }
        
    except json.JSONDecodeError as e:
        print(f"[Planner Error] JSON 解析失败：{e}，响应内容：{response.content}")
        return {
            "next": "Supervisor", 
            "workflow_steps": [], 
            "current_step": 0, 
            "executed_nodes": [],
            "workflow_plan": ""
        }
    except Exception as e:
        print(f"[Planner Error] 规划失败：{e}，回退到 Supervisor 模式")
        return {
            "next": "Supervisor", 
            "workflow_steps": [], 
            "current_step": 0, 
            "executed_nodes": [],
            "workflow_plan": ""
        }

def build_multi_agent_system():
    """编译多智能体状态图并挂载持久化记忆体。"""
    workflow = StateGraph(AgentState)
    workflow.add_node("Planner", planner_agent)
    workflow.add_node("Supervisor", supervisor_agent)
    workflow.add_node("Searcher", searcher_agent)
    workflow.add_node("Ingester", ingester_agent)
    workflow.add_node("Reader", reader_agent)
    
    workflow.set_entry_point("Planner")
    workflow.add_edge("Planner", "Supervisor")
    
    for node in ["Searcher", "Ingester", "Reader"]:
        workflow.add_edge(node, "Supervisor")
    
    workflow.add_conditional_edges(
        "Supervisor", 
        lambda x: x["next"], 
        {
            "Searcher": "Searcher", 
            "Ingester": "Ingester", 
            "Reader": "Reader", 
            "FINISH": END,
            "Planner": "Planner"
        }
    )
    
    memory = MemorySaver()
    return workflow.compile(checkpointer=memory)

if __name__ == "__main__":
    app = build_multi_agent_system()
    
    # 设定固定的会话标识以保持长时记忆
    config = {"configurable": {"thread_id": "scholar_rag_session_01"}, "recursion_limit": 20}
    
    while True:
        try:
            query = input("\n[User] >>> ").strip()
            if not query: continue
            if query.lower() in ['exit', 'quit']: break
            
            # 使用配置参数激活记忆体
            for event in app.stream({"messages": [HumanMessage(content=query)]}, config):
                for node, state in event.items():
                    if node != "Supervisor":
                        print(f"\n{node}: {state['messages'][-1].content}\n")
            
            # 【新增】显示记忆统计信息
            stats = get_memory_statistics()
            print(f"\n[Memory Stats] 短期：{stats['short_term_count']} | 中期：{stats['mid_term_count']} | 长期：{stats['long_term_count']} | 总轮次：{stats['total_turns']}")
                    
        except Exception as e: 
            print(f"[Fatal Error] 系统运行异常：{e}")