import logging
from typing import List, Dict, Any
from qdrant_client import QdrantClient
from qdrant_client.http import models

logger = logging.getLogger(__name__)

class QdrantManager:
    """向量数据库持久化管理组件。"""
    def __init__(self, collection_name: str = "scholar_papers", vector_size: int = 1024, persist_dir: str = "./qdrant_db"):
        self.client = QdrantClient(path=persist_dir)
        self.collection_name = collection_name
        self.vector_size = vector_size
        self._init_collection()

    def _init_collection(self):
        """初始化向量集合并配置余弦相似度度量。"""
        collections_response = self.client.get_collections()
        collection_names = [c.name for c in collections_response.collections]
        
        if self.collection_name not in collection_names:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(size=self.vector_size, distance=models.Distance.COSINE),
            )
            logger.info(f"[Qdrant] 集合 {self.collection_name} 创建成功。")
        else:
            logger.info(f"[Qdrant] 成功挂载持久化集合: {self.collection_name}")

    def upsert_vectors(self, texts: List[str], vectors: List[List[float]], metadatas: List[Dict[str, Any]]):
        """执行向量与 Payload 数据的高效插入。"""
        points = [
            models.PointStruct(
                id=i, 
                vector=vectors[i],
                payload={"text": texts[i], "meta": metadatas[i]}
            ) for i in range(len(texts))
        ]
        self.client.upsert(collection_name=self.collection_name, points=points)
        logger.info(f"[Qdrant] 成功同步 {len(points)} 个向量点位。")

    def search_vectors(self, query_vector: List[float], limit: int = 15, query_filter: models.Filter = None):
        """执行向量近似最近邻检索，支持多条件过滤。"""
        response = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_vector,
            limit=limit,
            query_filter=query_filter
        )
        return response