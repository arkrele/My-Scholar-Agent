import os
import re
import glob
import urllib.request
from typing import Tuple, List
from langchain_core.documents import Document
from core.document_parser import RAGFlowPaperParser
from core.hybrid_retriever import HybridRetrieverEngine

def process_documents(user_input: str, hybrid_engine: HybridRetrieverEngine) -> Tuple[List[str], List[str], List[str]]:
    """
    处理文档下载与入库逻辑
    
    Args:
        user_input: 用户输入的文本
        hybrid_engine: 混合检索引擎实例
        
    Returns:
        Tuple[success_list, bg_list, fail_list]: 成功、后台处理、失败的文件列表
    """
    success_list, bg_list, fail_list = [], [], []
    parser = RAGFlowPaperParser()
    
    # 路径识别逻辑
    path_match = re.search(r'([a-zA-Z]:\\[\w\\\-\.]+)', user_input)
    if path_match:
        local_dir = path_match.group(1)
        print(f"[Status] 识别本地路径: {local_dir}")
        
        if os.path.exists(local_dir):
            if os.path.isfile(local_dir) and local_dir.lower().endswith('.pdf'):
                pdf_files = [local_dir]
            elif os.path.isdir(local_dir):
                pdf_files = glob.glob(os.path.join(local_dir, "*.pdf"))
            else:
                pdf_files = []

            if not pdf_files:
                fail_list.append(f"路径 {local_dir} 下未发现有效 PDF 文件")
                return success_list, bg_list, fail_list
            
            for pdf_path in pdf_files:
                base_name = os.path.basename(pdf_path)
                try:
                    print(f"   (Processing) 提交解析任务: {base_name}")
                    docs = parser.parse_pdf(pdf_path, paper_id=base_name)
                    if docs:
                        hybrid_engine.ingest_documents(docs)
                        success_list.append(base_name)
                except RuntimeWarning: 
                    bg_list.append(base_name)
                except Exception as e: 
                    fail_list.append(f"{base_name} ({str(e)})")
                    print(f"   [Error] 入库失败: {base_name} -> {e}")
        else:
            fail_list.append(f"目标路径不存在: {local_dir}")
            return success_list, bg_list, fail_list
    else:
        # 链接提取与下载逻辑
        valid_urls = list(set(re.findall(r'https?://arxiv\.org[^\s<>"\',]+', user_input)))
        valid_urls = [u.rstrip('.,;。，！!])】') for u in valid_urls]

        if not valid_urls:
            fail_list.append("未能提取到有效资源链接或本地路径")
            return success_list, bg_list, fail_list

        download_dir = os.path.join(os.getcwd(), "downloaded_papers")
        os.makedirs(download_dir, exist_ok=True)

        for url in valid_urls:
            try:
                if "arxiv.org/abs/" in url: url = url.replace("/abs/", "/pdf/")
                if not url.endswith(".pdf"): url += ".pdf"
                
                base_name = url.split('/')[-1]
                local_path = os.path.join(download_dir, base_name)

                print(f"   (Download) 正在下载资源: {base_name}")
                req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
                with urllib.request.urlopen(req, timeout=40.0) as resp:
                    with open(local_path, 'wb') as f: f.write(resp.read())
                
                print(f"   (Processing) 提交解析任务...")
                docs = parser.parse_pdf(local_path, paper_id=base_name)
                if docs:
                    hybrid_engine.ingest_documents(docs)
                    success_list.append(base_name)
            except RuntimeWarning: 
                bg_list.append(base_name)
            except Exception as e: 
                fail_list.append(f"{url} ({str(e)})")
                print(f"   [Error] 链接处理失败: {url} -> {e}")
    
    return success_list, bg_list, fail_list
