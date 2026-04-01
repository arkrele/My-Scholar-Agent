import logging
import os
import pickle
import jieba
import torch
import contextlib
from typing import List
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from rank_bm25 import BM25Okapi
from qdrant_client.http import models
from dotenv import load_dotenv
from db.qdrant_manager import QdrantManager
from core.reranker import ScholarReranker
from transformers import AutoTokenizer, AutoModel, BitsAndBytesConfig, PreTrainedModel
from peft import PeftModel

load_dotenv()
logger = logging.getLogger(__name__)

# =====================================================================
# [Core] 4-bit 量化异常拦截机制
# =====================================================================
@contextlib.contextmanager
def suppress_quantization_to_error():
    """拦截 4-bit 量化模型在加载过程中抛出的非关键性 ValueError 异常。"""
    original_to = PreTrainedModel.to
    
    def safe_to(self, *args, **kwargs):
        try:
            return original_to(self, *args, **kwargs)
        except ValueError as e:
            if "4-bit" in str(e) or "8-bit" in str(e):
                return self
            raise e
            
    PreTrainedModel.to = safe_to
    try:
        yield
    finally:
        PreTrainedModel.to = original_to

# =====================================================================
# QLoRA Embedding 模型加载器
# =====================================================================
class LocalQLoRAEmbeddings(Embeddings):
    def __init__(self, base_model_name="BAAI/bge-m3", peft_model_path="./fine_tuned_bge_m3_eeg_qlora"):
        print("[Embedding] 正在加载微调后的 QLoRA 向量模型...")
        self.tokenizer = AutoTokenizer.from_pretrained(base_model_name)
        
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True
        )
        
        # 加载量化模型与 Peft 权重
        with suppress_quantization_to_error():
            base_model = AutoModel.from_pretrained(
                base_model_name, 
                quantization_config=quantization_config,
                device_map={"": 0} 
            )
            
            if os.path.exists(peft_model_path):
                self.model = PeftModel.from_pretrained(base_model, peft_model_path, device_map={"": 0})
                print("[Embedding] 领域适配器 LoRA 权重注入成功。")
            else:
                self.model = base_model
                print("[Warning] 未检测到微调权重，已回退至原始 BGE-M3 模型。")
                
        # [Memory Optimization] 参数与缓冲区显存同步机制
        # 强制将量化后残留于 CPU 的参数和缓冲区迁移至指定 GPU
        for name, param in self.model.named_parameters():
            if param.device.type == 'cpu':
                param.data = param.data.to("cuda:0")
                
        for name, buffer in self.model.named_buffers():
            if buffer.device.type == 'cpu':
                buffer.data = buffer.data.to("cuda:0")
                
        self.model.eval()

    def _get_embedding(self, texts: List[str]) -> List[List[float]]:
        """执行文本向量化推理。"""
        inputs = self.tokenizer(texts, padding=True, truncation=True, max_length=384, return_tensors="pt")
        inputs = {k: v.to("cuda:0") for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            embeddings = outputs.last_hidden_state[:, 0]
            embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
            
        return embeddings.cpu().tolist()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """执行批量文档向量化。"""
        batch_size = 8
        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            all_embeddings.extend(self._get_embedding(batch_texts))
        return all_embeddings

    def embed_query(self, text: str) -> List[float]:
        """执行单次查询向量化。"""
        return self._get_embedding([text])[0]

# =====================================================================
# 混合检索执行引擎
# =====================================================================
class HybridRetrieverEngine:
    def __init__(self):
        self.embeddings = LocalQLoRAEmbeddings(
            base_model_name="BAAI/bge-m3",
            peft_model_path="./fine_tuned_bge_m3_eeg_qlora" 
        )
        
        self.db = QdrantManager(collection_name="scholar_papers", vector_size=1024)
        self.reranker = ScholarReranker()
        self.bm25_index = None
        self.documents: List[Document] = []
        self._load_bm25()

    def _load_bm25(self):
        """从持久化文件加载 BM25 索引。"""
        if os.path.exists("bm25_index.pkl") and os.path.exists("documents.pkl"):
            try:
                with open("bm25_index.pkl", "rb") as f:
                    self.bm25_index = pickle.load(f)
                with open("documents.pkl", "rb") as f:
                    self.documents = pickle.load(f)
            except Exception as e:
                logger.warning(f"[Loader Error] 无法加载 BM25 缓存数据: {e}")

    def ingest_documents(self, documents: List[Document]):
        """执行文档入库流：包含 BM25 索引构建与向量数据库更新。"""
        print(f"[Ingest] 正在为 {len(documents)} 个语义片段构建索引...")
        self.documents.extend(documents) 

        tokenized_corpus = [[w for w in jieba.lcut(doc.page_content.lower()) if w.strip()] for doc in self.documents]
        self.bm25_index = BM25Okapi(tokenized_corpus)
        
        with open("bm25_index.pkl", "wb") as f:
            pickle.dump(self.bm25_index, f)
        with open("documents.pkl", "wb") as f:
            pickle.dump(self.documents, f)

        texts = [d.page_content for d in documents]
        vectors = self.embeddings.embed_documents(texts)
        self.db.upsert_vectors(texts, vectors, [d.metadata for d in documents])
        print("[Ingest] 混合检索索引构建完毕。")

    def _rrf_fusion(self, bm25_docs: List[Document], vector_docs: List[Document], k=60) -> List[Document]:
        """执行倒数秩融合 (Reciprocal Rank Fusion, RRF) 算法。"""
        rrf_scores = {}
        doc_map = {}
        
        for rank, doc in enumerate(bm25_docs):
            content = doc.page_content
            rrf_scores[content] = rrf_scores.get(content, 0.0) + 1.0 / (k + rank + 1)
            doc_map[content] = doc
            
        for rank, doc in enumerate(vector_docs):
            content = doc.page_content
            rrf_scores[content] = rrf_scores.get(content, 0.0) + 1.0 / (k + rank + 1)
            doc_map[content] = doc

        sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        return [doc_map[content] for content, _ in sorted_docs]

    def retrieve_and_rerank(self, query: str, top_k: int = 5, paper_id: str = None):
        """执行检索流：向量初步召回、BM25 召回、RRF 融合及重排序。"""
        print(f"[Retriever] 启动检索流 | 查询: '{query}' | 范围: {paper_id if paper_id else '全局'}")

        # 1. 向量检索召回
        query_filter = None
        if paper_id:
            query_filter = models.Filter(
                must=[models.FieldCondition(key="meta.paper_id", match=models.MatchValue(value=paper_id))]
            )
        
        try:
            query_vector = self.embeddings.embed_query(query)
            qdrant_results = self.db.search_vectors(query_vector, limit=top_k * 3, query_filter=query_filter)
            vector_docs = [
                Document(page_content=res.payload["text"], metadata=res.payload["meta"]) 
                for res in qdrant_results
            ]
        except Exception as e:
            print(f"[Error] 向量检索阶段失败: {e}")
            vector_docs = []

        # 2. BM25 关键词召回
        bm25_docs = []
        if self.bm25_index and self.documents:
            tokenized_query = [w for w in jieba.lcut(query.lower()) if w.strip()]
            raw_bm25_docs = self.bm25_index.get_top_n(tokenized_query, self.documents, n=top_k * 5)
            
            if paper_id:
                bm25_docs = [d for d in raw_bm25_docs if d.metadata.get("paper_id") == paper_id][:top_k * 3]
            else:
                bm25_docs = raw_bm25_docs[:top_k * 3]

        if not vector_docs and not bm25_docs:
            print("[Warning] 基础召回阶段未命中相关文档。")
            return []

        # 3. RRF 融合与交叉编码器重排序
        fused_docs = self._rrf_fusion(bm25_docs, vector_docs)
        print(f"[Reranker] 已融合 {len(fused_docs)} 个候选片段，执行深度重排序...")

        try:
            final_docs = self.reranker.rerank(query, fused_docs, top_k=top_k)
            print(f"[Retriever] 流程结束，返回前 {len(final_docs)} 个重排序片段。")
            return final_docs
        except Exception as e:
            print(f"[Error] 重排序异常: {e}，返回 RRF 原始排序结果。")
            return fused_docs[:top_k]