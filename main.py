from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import asyncio
from core.hybrid_retriever import HybridRetrieverEngine
from core.agent_graph import ScholarAgent

# 初始化 FastAPI 应用实例
app = FastAPI(title="ScholarRAG Enterprise API", version="1.0")

# 执行全局单例组件初始化
retriever_engine = HybridRetrieverEngine() 
scholar_agent = ScholarAgent(retriever_engine)

class QueryRequest(BaseModel):
    query: str
    paper_id: str = None # 可选参数：指定文献标识符
    require_citation: bool = True

class QueryResponse(BaseModel):
    answer: str
    citations: list[dict]

@app.post("/api/v1/chat", response_model=QueryResponse)
async def chat_with_paper(request: QueryRequest):
    """
    处理学术问答请求。
    通过异步线程池调用 RAG 流水线，以防止阻塞 FastAPI 主事件循环。
    """
    try:
        def run_rag_pipeline():
            # 初始化状态向量
            state = {
                "original_question": request.query,
                "current_question": request.query,
                "paper_id": request.paper_id
            }
            
            # 步骤 1：执行文献检索
            # 为确保引文溯源的完整性，此处直接调用 retrieve 方法，不经过语义缓存拦截
            retrieve_res = scholar_agent.retrieve(state)
            
            # 步骤 2：执行回答生成
            gen_res = scholar_agent.generate(retrieve_res)
            return retrieve_res, gen_res

        # 将同步阻塞操作移交至线程池执行
        retrieve_res, gen_res = await asyncio.to_thread(run_rag_pipeline)
        
        # 提取检索片段与生成结果
        top_docs = retrieve_res.get("documents", [])
        answer = gen_res.get("generation", "未能生成有效的回答。")

        # 封装引文溯源数据（Citations）
        citations = [
            {
                "chunk_id": i, 
                "content": d.page_content, 
                "metadata": d.metadata
            } 
            for i, d in enumerate(top_docs)
        ]
        
        return QueryResponse(answer=answer, citations=citations)

    except Exception as e:
        # 捕获异常并返回 500 错误响应
        raise HTTPException(status_code=500, detail=f"Internal Server Error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    # 启动生产级 Uvicorn 服务器
    uvicorn.run(app, host="0.0.0.0", port=8000)