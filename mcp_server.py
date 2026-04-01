import sys
import os
import json
import warnings
import glob
import urllib.request
from urllib.parse import urlparse


WORKING_DIR = r"D:\rag-agent"
os.chdir(WORKING_DIR)

# 自动清理数据库文件锁
lock_file = os.path.join("qdrant_db", ".lock")
if os.path.exists(lock_file):
    try:
        os.remove(lock_file)
    except Exception:
        pass

# 规范化字符编码配置
try:
    if sys.stdout: sys.stdout.reconfigure(encoding='utf-8')
    if sys.stderr: sys.stderr.reconfigure(encoding='utf-8')
except Exception:
    pass

warnings.filterwarnings("ignore")

_real_stdout = sys.stdout
sys.stdout = sys.stderr


from mcp.server.fastmcp import FastMCP
from core.document_parser import RAGFlowPaperParser
from core.hybrid_retriever import HybridRetrieverEngine
from core.agent_graph import ScholarAgent
from core.arxiv_searcher import ArxivSearcher

# 初始化单例组件
parser = RAGFlowPaperParser()
retriever = HybridRetrieverEngine()
scholar_agent = ScholarAgent(retriever)
arxiv_searcher = ArxivSearcher()               
mcp = FastMCP("Scholar_RAG_Server")

CATALOG_FILE = "paper_catalog.json"

def load_catalog():
    """检索本地文献目录映射。"""
    if os.path.exists(CATALOG_FILE):
        try:
            with open(CATALOG_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

def save_catalog(paper_id: str, filename: str):
    """持久化文献目录映射关系。"""
    cat = load_catalog()
    cat[paper_id] = filename
    with open(CATALOG_FILE, "w", encoding="utf-8") as f:
        json.dump(cat, f, ensure_ascii=False, indent=4)

# =========================================================
# 3. MCP 工具集定义 (MCP Toolsets)
# =========================================================

@mcp.tool(name="download_and_ingest_paper")
def download_and_ingest_paper(pdf_url: str) -> str:
    """
    在线文献自动获取与同步入库工具。
    参数: pdf_url (str) - 目标文献的直接 PDF 下载链接。
    """
    try:
        download_dir = os.path.join(os.getcwd(), "downloaded_papers")
        if not os.path.exists(download_dir):
            os.makedirs(download_dir)

        parsed_url = urlparse(pdf_url)
        base_name = os.path.basename(parsed_url.path)
        if not base_name.endswith('.pdf'):
            base_name += '.pdf'
            
        local_pdf_path = os.path.join(download_dir, base_name)

        req = urllib.request.Request(pdf_url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=60.0) as response, open(local_pdf_path, 'wb') as out_file:
            out_file.write(response.read())
            
        return parse_local_paper(local_pdf_path)

    except Exception as e:
        return f"[Error] 资源获取失败: {str(e)}"
    
@mcp.tool()
def search_arxiv_papers(query: str, max_results: int = 5) -> str:
    """
    Arxiv 平台在线文献检索工具。
    当用户需要调研特定领域的最新学术进展或获取文献原始链接时调用。
    """
    return arxiv_searcher.search_papers(query, max_results)

@mcp.tool()
def parse_local_paper(pdf_path: str, paper_id: str = "") -> str:
    """
    本地 PDF 文献结构化同步工具。
    """
    try:
        if not paper_id:
            catalog = load_catalog()
            base_name = os.path.splitext(os.path.basename(pdf_path))[0]
            paper_id = f"{base_name}_{len(catalog)+1:02d}"

        # 执行 PDF 结构化解析
        chunks = parser.parse_pdf(pdf_path, paper_id)
        # 执行向量化与索引构建
        retriever.ingest_documents(chunks)
        save_catalog(paper_id, os.path.basename(pdf_path))
        return f"[Status] 文献入库成功：[{paper_id}] 已完成向量化，总计处理 {len(chunks)} 个语义单元。"
        
    except RuntimeWarning as w:
        if str(w) == "MINERU_RUNNING_IN_BACKGROUND":
            return (f"[Status] 视觉解析引擎已在独立进程中启动。\n"
                    f"请在系统弹出的控制台窗口中观察解析进度。\n"
                    f"待进程结束后，再次调用入库指令以完成最终的语义索引同步。")
        return f"[Warning] 运行告警: {str(w)}"
    except Exception as e:
        return f"[Error] 入库流程异常：{str(e)}"

@mcp.tool()
def search_knowledge_base(query: str, paper_id: str = "") -> str:
    """
    本地学术知识库语义检索工具。
    集成语义缓存引擎，针对同义提问提供毫秒级响应。
    """
    try:
        pid_filter = paper_id if paper_id else None
        
        # 调用集成语义缓存的 Agent 接口
        result = scholar_agent.ask(query, paper_id=pid_filter)
        
        return str(result)
    except Exception as e:
        return f"[Error] 知识检索失败: {str(e)}"

@mcp.tool()
def list_parsed_papers() -> str:
    """查询并列出当前知识库已同步的文献目录。"""
    cat = load_catalog()
    if not cat: 
        return "[Status] 知识库目前为空。"
    return "[Database Catalog]\n" + "\n".join([f"- [{k}] {v}" for k, v in cat.items()])

if __name__ == "__main__":
    # 恢复标准输出并运行 MCP 服务
    sys.stdout = _real_stdout
    mcp.run()