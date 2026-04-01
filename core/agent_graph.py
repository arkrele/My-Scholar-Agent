import os
import pickle
import numpy as np
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

load_dotenv()

class ScholarAgent:
    def __init__(self, retriever_engine, cache_threshold=0.95):
        self.retriever = retriever_engine
        
        # 初始化文本生成大模型
        self.llm = ChatOpenAI(
            model="Qwen/Qwen2.5-72B-Instruct", 
            max_tokens=2048,
            temperature=0.1 
        )

        # 初始化语义缓存引擎
        self.cache_file = "semantic_cache.pkl"
        self.cache_threshold = cache_threshold
        self.cache_data = [] # 数据结构: [{"vector": np.array, "question": str, "answer": str}]
        self._load_cache()

    def _load_cache(self):
        if os.path.exists(self.cache_file):
            # 加载缓存数据(pickle二进制存储)
            try:
                with open(self.cache_file, "rb") as f:
                    self.cache_data = pickle.load(f)
                print(f"[Semantic Cache] 成功加载 {len(self.cache_data)} 条历史缓存记录。")
            except Exception as e:
                print(f"[Semantic Cache Error] 缓存读取失败: {e}")

    def _save_cache(self):
        with open(self.cache_file, "wb") as f:
            pickle.dump(self.cache_data, f)

    def check_cache(self, query: str) -> str:
        """计算当前查询与历史缓存的语义相似度。"""
        if not self.cache_data:
            return None
        try:
            # 1. 当前查询向量化
            query_vector = np.array(self.retriever.embeddings.embed_query(query))
            
            # 2. 并行计算余弦相似度
            cached_vectors = np.array([item["vector"] for item in self.cache_data])
            dot_products = np.dot(cached_vectors, query_vector)
            norms = np.linalg.norm(cached_vectors, axis=1) * np.linalg.norm(query_vector)
            similarities = dot_products / norms
            
            # 3. 获取最大相似度匹配项
            max_idx = np.argmax(similarities)
            max_score = similarities[max_idx]
            
            if max_score >= self.cache_threshold:
                matched_q = self.cache_data[max_idx]["question"]
                print(f"\n[Cache HIT] 语义缓存命中，相似度: {max_score:.3f}")
                print(f"   (匹配历史查询: '{matched_q}')\n")
                return self.cache_data[max_idx]["answer"]
        except Exception as e:
            print(f"[Cache Error] 相似度计算异常: {e}")
        
        print("\n[Cache MISS] 未命中缓存，执行全链路检索与生成...\n")
        return None

    def add_to_cache(self, query: str, answer: str):
        """将查询与生成的回答对写入缓存。"""
        try:
            query_vector = np.array(self.retriever.embeddings.embed_query(query))
            self.cache_data.append({
                "vector": query_vector,
                "question": query,
                "answer": answer
            })
            self._save_cache()
        except Exception as e:
            pass

    def ask(self, query: str, paper_id: str = None) -> str:
        """统一问答接口（集成语义缓存拦截）。"""
        # 1. 检查语义缓存
        cached_answer = self.check_cache(query)
        if cached_answer:
            return cached_answer
            
        # 2. 执行常规检索与生成
        retrieve_res = self.retrieve({"original_question": query, "paper_id": paper_id})
        gen_res = self.generate({"original_question": query, "documents": retrieve_res["documents"]})
        final_answer = gen_res.get("generation", "未能生成结果")
        
        # 3. 更新语义缓存
        self.add_to_cache(query, final_answer)
        return final_answer

    def retrieve(self, state: dict):
        query = state.get("current_question", state["original_question"])
        paper_id = state.get("paper_id") 
        
        print(f"[Retriever] 开始检索文献: {query}")
        docs = self.retriever.retrieve_and_rerank(query, top_k=12, paper_id=paper_id)
        return {"documents": docs, "current_question": query, "paper_id": paper_id}

    def generate(self, state: dict):
        print("[Generator] 调用语言模型生成回答...")
        
        docs = state.get("documents", [])[:5] 
        question = state.get("original_question")
        
        context_text = ""
        for i, doc in enumerate(docs):
            content = doc.page_content
            context_text += f"[引用块 {i}]\n{content}\n\n"

        prompt_text = f"""你是一个专业的学术研究助手。请基于提供的文献文本严谨地回答用户问题。
        【核心约束】
        1. 回答必须完全基于提供的上下文内容。
        2. 若上下文中包含已解析的 Markdown 表格数据，请准确提取并整合至回答中。
        
        【文献文本片段】
        {context_text}
        
        【用户问题】
        {question}
        """

        msg = HumanMessage(content=prompt_text)
        
        try:
            response = self.llm.invoke([msg])
            return {"generation": response.content}
        except Exception as e:
            print(f"[Generator Error] 模型调用失败: {e}")
            return {"generation": "系统异常：调用大语言模型时发生错误。"}