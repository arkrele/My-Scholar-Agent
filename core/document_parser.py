import os
import sys
import glob
import subprocess
import logging
import re
import base64
import io
from PIL import Image
from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter, MarkdownHeaderTextSplitter
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ==========================================
# [Core] 底层图像压缩模块
# ==========================================
def encode_image(image_path, max_size=1024):
    """对图像执行 L2 归一化缩放并转换为 Base64 编码。"""
    try:
        with Image.open(image_path) as img:
            img = img.convert("RGB")
            width, height = img.size
            if width > max_size or height > max_size:
                ratio = min(max_size / width, max_size / height)
                new_size = (int(width * ratio), int(height * ratio))
                img = img.resize(new_size, Image.Resampling.LANCZOS)
            buffered = io.BytesIO()
            img.save(buffered, format="JPEG", quality=85)
            return base64.b64encode(buffered.getvalue()).decode('utf-8')
    except Exception as e:
        logger.error(f"[Image Error] 图像预处理失败: {e}")
        return None

class RAGFlowPaperParser:
    def __init__(self):
        headers_to_split_on = [("#", "Header 1"), ("##", "Header 2"), ("###", "Header 3")]
        self.md_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
        self.text_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)

    def parse_pdf(self, pdf_path: str, paper_id: str) -> List[Document]:
        """解析 PDF 文献并提取结构化切片。"""
        base_name = os.path.splitext(os.path.basename(pdf_path))[0]
        output_dir = os.path.join(os.getcwd(), "mineru_output")
        if not os.path.exists(output_dir): os.makedirs(output_dir)
        
        paper_output_dir = os.path.join(output_dir, base_name)
        magic_pdf_exe = os.path.join(sys.prefix, "Scripts", "magic-pdf.exe")
        #检查缓存的解析结果
        md_files = []
        if os.path.exists(paper_output_dir):
            md_files = glob.glob(os.path.join(paper_output_dir, "**", "*.md"), recursive=True)
        main_md_files = [f for f in md_files if not f.endswith(("_layout.md", "_middle.md"))]
        
        if not main_md_files:
            logger.info(f"[MinerU] 启动 GPU 结构化解析流: {base_name}")
            print(f"[Status] 正在调用 MinerU 解析引擎，该过程涉及密集算力消耗，请稍候...")
            
            cmd = f'"{magic_pdf_exe}" -p "{pdf_path}" -o "{output_dir}" -m auto'
            
            # 使用 Popen 执行并捕获标准错误流
            process = subprocess.Popen(cmd,
                                       shell=True,
                                       stdout=subprocess.PIPE,
                                       stderr=subprocess.PIPE,
                                       text=True)
            stdout, stderr = process.communicate()
            
            if process.returncode != 0:
                logger.error(f"[MinerU Error] 解析进程非正常退出，错误日志:\n{stderr}")
                raise Exception(f"[Error] MinerU 引擎执行崩溃。")
                
            md_files = glob.glob(os.path.join(paper_output_dir, "**", "*.md"), recursive=True)
            main_md_files = [f for f in md_files if not f.endswith(("_layout.md", "_middle.md"))]
            
            if not main_md_files:
                raise Exception(f"[Error] 解析完成但未能定位 Markdown 输出文件。")

        # 执行 Markdown 语义切分
        logger.info(f"[Parser] 文献解析完毕，正在执行语义切块...")
        target_md_file = main_md_files[0]

        with open(target_md_file, "r", encoding="utf-8") as f:
            full_markdown_text = f.read()

        final_chunks = []
        chunk_idx = 0
        for doc in self.md_splitter.split_text(full_markdown_text):
            for chunk in self.text_splitter.split_documents([doc]):
                meta = {"paper_id": paper_id, "chunk_index": chunk_idx}
                meta.update(chunk.metadata) 
                chunk.metadata = meta
                final_chunks.append(chunk)
                chunk_idx += 1
                
        # 视觉增强：拦截并处理图表元素
        logger.info("[VLM] 启动视觉图表拦截器，执行图像语义提取...")
        final_chunks = self._process_docs_with_vlm(final_chunks)
                
        return final_chunks
        
    def _process_docs_with_vlm(self, docs: List[Document]) -> List[Document]:
        """调用多模态大模型执行图像至结构化文本的转换。"""
        vlm = ChatOpenAI(
            model="Qwen/Qwen2-VL-72B-Instruct", 
            max_tokens=2048, 
            temperature=0.1
        )
        
        for doc in docs:
            content = doc.page_content
            img_matches = re.finditer(r'!\[.*?\]\((.*?\.jpg|.*?\.png|.*?\.jpeg)\)', content)
            
            for match in img_matches:
                full_img_tag = match.group(0) 
                img_path = match.group(1)      
                
                basename = os.path.basename(img_path)
                real_path = None
                for root, dirs, files in os.walk(os.getcwd()):
                    if basename in files:
                        real_path = os.path.join(root, basename)
                        break
                
                if not real_path: continue
                b64_data = encode_image(real_path)
                if not b64_data: continue

                logger.info(f"[VLM] 正在处理图像资源: {basename}")
                prompt = """你是一个专业的学术数据结构化助手。
                请分析图像中的表格或关键学术信息，将其完整转化为 Markdown 格式。
                要求：
                1. 确保数据提取的精确性。
                2. 仅输出 Markdown 代码块，严禁输出任何解释性描述。"""
                
                msg = HumanMessage(content=[
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_data}"}}
                ])
                
                try:
                    res = vlm.invoke([msg])
                    md_table = res.content.strip()
                    doc.page_content = doc.page_content.replace(full_img_tag, f"\n[视觉语义解析结果]:\n{md_table}\n")
                except Exception as e:
                    logger.error(f"[VLM Error] 图像转换异常: {e}")
                    
        return docs