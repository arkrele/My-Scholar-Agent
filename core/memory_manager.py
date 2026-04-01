import os
import json
import pickle
from typing import List, Dict, Any, Optional, Tuple
from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from dotenv import load_dotenv

load_dotenv()

class HierarchicalMemoryManager:
    """分层式记忆管理器
    
    架构说明:
    - short_term: 最近未摘要的对话 (完整保留)
    - mid_term: 最近的 3 次对话摘要
    - long_term: 关键事实列表 (永久保留)
    """
    
    def __init__(self, 
                 summary_interval: int = 5,
                 max_fact_length: int = 100,
                 cache_file: str = "memory_cache.pkl"):
        """初始化分层记忆管理器
        
        Args:
            summary_interval: 每 N 轮对话生成一次摘要
            max_fact_length: 关键事实最大长度 (字符数)
            cache_file: 记忆持久化缓存文件路径
        """
        self.summary_interval = summary_interval
        self.max_fact_length = max_fact_length
        self.cache_file = cache_file
        
        # 初始化摘要生成 LLM (使用轻量化模型优化延迟)
        self.summarizer_llm = ChatOpenAI(
            model="Qwen/Qwen2.5-7B-Instruct",
            temperature=0.3,
            max_tokens=500
        )
        
        # 初始化事实提取 LLM
        self.fact_extractor_llm = ChatOpenAI(
            model="Qwen/Qwen2.5-7B-Instruct",
            temperature=0.1,
            max_tokens=300
        )
        
        # 加载或初始化记忆存储
        self.short_term: List[BaseMessage] = []
        self.mid_term: List[str] = []
        self.long_term: List[str] = []
        self.total_turn_count: int = 0
        
        self._load_memory()
    
    def _load_memory(self):
        """从持久化文件加载记忆数据"""
        if os.path.exists(self.cache_file):
            try:
                with open(self.cache_file, "rb") as f:
                    data = pickle.load(f)
                    self.short_term = data.get("short_term", [])
                    self.mid_term = data.get("mid_term", [])
                    self.long_term = data.get("long_term", [])
                    self.total_turn_count = data.get("total_turn_count", 0)
                print(f"[Memory] 成功加载历史记忆：{len(self.short_term)} 条短期 + {len(self.mid_term)} 条中期 + {len(self.long_term)} 条长期")
            except Exception as e:
                print(f"[Memory Error] 缓存读取失败：{e}，已初始化为空记忆")
                self._save_memory()
        else:
            print("[Memory] 初始化空记忆存储")
            self._save_memory()
    
    def _save_memory(self):
        """将记忆数据持久化到磁盘"""
        try:
            with open(self.cache_file, "wb") as f:
                pickle.dump({
                    "short_term": self.short_term,
                    "mid_term": self.mid_term,
                    "long_term": self.long_term,
                    "total_turn_count": self.total_turn_count
                }, f)
        except Exception as e:
            print(f"[Memory Error] 保存失败：{e}")
    
    def add_messages(self, messages: List[BaseMessage]):
        """添加新消息到短期记忆
        
        Args:
            messages: 消息列表 (通常包含一轮对话的问答)
        """
        self.short_term.extend(messages)
        self.total_turn_count += len([m for m in messages if isinstance(m, HumanMessage)])
    
    def _estimate_tokens(self, text: str) -> int:
        """估算文本的 token 数量
        
        Args:
            text: 输入文本
            
        Returns:
            估算的 token 数 (按中文字符数*1.5 粗略估算)
        """
        return int(len(text) * 1.5)
    
    def _generate_summary(self, conversation_text: str) -> str:
        """生成对话摘要
        
        Args:
            conversation_text: 完整对话文本
            
        Returns:
            摘要文本 (200-300 字)
        """
        prompt = SystemMessage(content=(
            "你是一个专业的对话摘要助手。\n\n"
            "任务要求:\n"
            "1. 用简洁的语言总结对话的核心内容\n"
            "2. 保留关键的研究主题、文献标题、重要结论\n"
            "3. 控制在 200-300 字之间\n"
            "4. 使用学术性语言，保持信息完整性\n\n"
            "对话内容:\n"
            f"{conversation_text}\n\n"
            "摘要:"
        ))
        
        try:
            response = self.summarizer_llm.invoke([prompt])
            return response.content.strip()
        except Exception as e:
            print(f"[Summary Error] 摘要生成失败：{e}")
            return f"对话摘要 (生成失败): {conversation_text[:200]}..."
    
    def _extract_key_facts(self, conversation_text: str) -> List[str]:
        """从对话中提取关键事实
        
        Args:
            conversation_text: 完整对话文本
            
        Returns:
            关键事实列表 (每条不超过 100 字)
        """
        prompt = SystemMessage(content=(
            "你是一个关键信息提取专家。\n\n"
            "任务:\n"
            "1. 从对话中提取需要永久保留的关键事实\n"
            "2. 包括但不限于：用户偏好、研究兴趣、重要决策、已完成的动作\n"
            "3. 每条事实控制在 100 字以内\n"
            "4. 如果没有值得永久保留的事实，返回空列表\n\n"
            "输出格式 (JSON 数组):\n"
            '["事实 1", "事实 2", ...]\n\n'
            "对话内容:\n"
            f"{conversation_text}\n\n"
            "关键事实列表:"
        ))
        
        try:
            response = self.fact_extractor_llm.invoke([prompt])
            content = response.content.strip()
            
            # 解析 JSON 数组
            if content.startswith("["):
                facts = json.loads(content)
                # 过滤超长事实
                return [f[:self.max_fact_length] for f in facts if len(f) <= self.max_fact_length * 1.5]
            else:
                return []
                
        except Exception as e:
            print(f"[Fact Extraction Error] 事实提取失败：{e}")
            return []
    
    def maybe_summarize(self) -> bool:
        """检查是否需要生成摘要，如需则执行
        
        触发条件：短期记忆中的对话轮次 >= summary_interval
        
        Returns:
            是否生成了摘要
        """
        # 计算短期记忆中的对话轮次 (HumanMessage 数量)
        human_messages = [m for m in self.short_term if isinstance(m, HumanMessage)]
        
        if len(human_messages) < self.summary_interval:
            return False
        
        print(f"[Memory] 达到摘要生成阈值 ({len(human_messages)} 轮对话)，开始生成摘要...")
        
        # 构建待摘要的对话文本
        conversation_text = ""
        for msg in self.short_term:
            role = "用户" if isinstance(msg, HumanMessage) else "助手"
            conversation_text += f"{role}: {msg.content}\n\n"
        
        # 生成对话摘要
        summary = self._generate_summary(conversation_text)
        self.mid_term.append(summary)
        print(f"[Memory] 生成摘要：{summary[:50]}...")
        
        # 提取并保存关键事实
        facts = self._extract_key_facts(conversation_text)
        if facts:
            self.long_term.extend(facts)
            # 限制长期记忆数量 (最多 20 条)
            if len(self.long_term) > 20:
                self.long_term = self.long_term[-20:]
            print(f"[Memory] 提取 {len(facts)} 条关键事实")
        
        # 清空短期记忆 (已摘要的部分)
        self.short_term = []
        
        # 限制中期记忆数量 (保留最近 3 条摘要)
        if len(self.mid_term) > 3:
            self.mid_term = self.mid_term[-3:]
        
        # 持久化保存
        self._save_memory()
        
        return True
    
    def get_context(self) -> str:
        """获取分层上下文
        
        返回格式:
        [关键事实]
        [最近摘要 1]
        [最近摘要 2]
        [最近摘要 3]
        [最近对话]
        
        Returns:
            格式化后的上下文字符串
        """
        context_parts = []
        
        # 1. 关键事实 (永久保留)
        if self.long_term:
            facts_text = "\n".join([f"- {fact}" for fact in self.long_term])
            context_parts.append(f"【关键事实】\n{facts_text}\n")
        
        # 2. 最近的 3 次摘要 (倒序排列，最近的在前)
        if self.mid_term:
            recent_summaries = self.mid_term[-3:][::-1]
            summaries_text = "\n\n".join([
                f"[摘要 {i+1}]\n{summary}" 
                for i, summary in enumerate(recent_summaries)
            ])
            context_parts.append(f"【历史摘要】\n{summaries_text}\n")
        
        # 3. 最近对话 (尚未摘要的部分)
        if self.short_term:
            recent_conversation = ""
            for msg in self.short_term[-10:]:  # 最多保留最近 10 条
                role = "用户" if isinstance(msg, HumanMessage) else "助手"
                recent_conversation += f"{role}: {msg.content}\n"
            context_parts.append(f"【最近对话】\n{recent_conversation}\n")
        
        return "\n".join(context_parts) if context_parts else "暂无历史对话记录"
    
    def get_context_for_node(self, node_name: str, state: Dict[str, Any]) -> str:
        """为特定节点获取优化的上下文
        
        Args:
            node_name: 节点名称 (如 "Supervisor", "Reader")
            state: 当前 AgentState
            
        Returns:
            针对该节点优化的上下文字符串
        """
        base_context = self.get_context()
        
        # 为不同节点定制上下文
        if node_name == "Supervisor":
            # Supervisor 需要完整的工作流状态
            workflow_info = state.get("workflow_plan", "")
            if workflow_info:
                base_context += f"\n【当前工作流】\n{workflow_info}\n"
        
        elif node_name == "Reader":
            # Reader 需要更多检索相关上下文
            documents = state.get("documents", [])
            if documents:
                doc_summary = f"已检索到 {len(documents)} 个文献片段"
                base_context += f"\n【检索状态】\n{doc_summary}\n"
        
        return base_context
    
    def reset_short_term(self):
        """重置短期记忆 (用于手动清理)"""
        self.short_term = []
        self._save_memory()
    
    def get_stats(self) -> Dict[str, Any]:
        """获取记忆统计信息
        
        Returns:
            包含各层记忆数量的字典
        """
        return {
            "short_term_count": len(self.short_term),
            "mid_term_count": len(self.mid_term),
            "long_term_count": len(self.long_term),
            "total_turns": self.total_turn_count,
            "cache_file": self.cache_file
        }


# ============================================================
# 便捷函数 (供外部模块直接调用)
# ============================================================

# 全局单例 (延迟初始化)
_memory_manager: Optional[HierarchicalMemoryManager] = None


def get_memory_manager() -> HierarchicalMemoryManager:
    """获取记忆管理器单例
    
    Returns:
        HierarchicalMemoryManager 实例
    """
    global _memory_manager
    if _memory_manager is None:
        _memory_manager = HierarchicalMemoryManager()
    return _memory_manager


def init_memory(summary_interval: int = 5, 
                max_fact_length: int = 100,
                cache_file: str = "memory_cache.pkl") -> HierarchicalMemoryManager:
    """初始化记忆管理器
    
    Args:
        summary_interval: 摘要生成间隔轮次
        max_fact_length: 关键事实最大长度
        cache_file: 缓存文件路径
        
    Returns:
        初始化后的记忆管理器实例
    """
    global _memory_manager
    _memory_manager = HierarchicalMemoryManager(
        summary_interval=summary_interval,
        max_fact_length=max_fact_length,
        cache_file=cache_file
    )
    return _memory_manager


def add_conversation_turn(human_msg: HumanMessage, ai_msg: AIMessage):
    """添加一轮对话到记忆中
    
    Args:
        human_msg: 用户消息
        ai_msg: AI 回复
    """
    manager = get_memory_manager()
    manager.add_messages([human_msg, ai_msg])
    manager.maybe_summarize()


def load_hierarchical_context() -> str:
    """加载分层上下文
    
    Returns:
        格式化后的上下文字符串
    """
    return get_memory_manager().get_context()


def should_summarize() -> bool:
    """检查是否需要生成摘要
    
    Returns:
        是否达到摘要生成阈值
    """
    manager = get_memory_manager()
    human_count = len([m for m in manager.short_term if isinstance(m, HumanMessage)])
    return human_count >= manager.summary_interval


def clear_memory():
    """清空所有记忆 (用于测试或重置)"""
    manager = get_memory_manager()
    manager.short_term = []
    manager.mid_term = []
    manager.long_term = []
    manager.total_turn_count = 0
    manager._save_memory()
    print("[Memory] 已清空所有记忆")


def get_memory_statistics() -> Dict[str, Any]:
    """获取记忆统计信息
    
    Returns:
        统计信息字典
    """
    return get_memory_manager().get_stats()
