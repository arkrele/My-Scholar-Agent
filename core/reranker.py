import requests
import os
from typing import List
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv()

class ScholarReranker:
    def __init__(self):
        self.api_key = os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("[Reranker Error] 环境变量中未找到 OPENAI_API_KEY。")
        self.url = "https://api.siliconflow.cn/v1/rerank"

    def rerank(self, query: str, documents: List[Document], top_k: int = 3) -> List[Document]:
        """调用远端服务对文档片段执行深度重排序。"""
        if not documents:
            return []
        
        payload = {
            "model": "BAAI/bge-reranker-v2-m3", 
            "query": query,
            "documents": [doc.page_content for doc in documents],
            "top_n": top_k
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        try:
            response = requests.post(self.url, json=payload, headers=headers)
            if response.status_code == 200:
                results = response.json().get("results", [])
                return [documents[r['index']] for r in results]
            else:
                # 输出详细错误日志以供诊断
                print(f"[Reranker Warning] API 调用失败 (Status: {response.status_code}): {response.text}")
                return documents[:top_k]
        except Exception as e:
            print(f"[Reranker Error] 请求过程发生异常: {e}")
            return documents[:top_k]