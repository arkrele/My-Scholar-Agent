import os
import json
import glob
import re
import pandas as pd
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. 环境配置加载
load_dotenv()

# 2. 初始化离线数据生成引擎 (使用大规模语言模型进行合成任务)
LLM_DATA_GENERATOR = ChatOpenAI(model="Qwen/Qwen2.5-72B-Instruct", temperature=0.7)

# 3. 标准化学术数据蒸馏提示词
SYSTEM_PROMPT = """你是一个专业的学术数据处理专家。
你的任务是根据提供的学术论文文本块（Positive），构建用于训练 Embedding 检索模型的高质量三元组数据。

【执行步骤】：
1. [Query 生成]：根据文本块内容反向推导出一个专业的学术检索问题（Query）。
   注意：无论原始文本语言如何，Query 必须统一使用中文提问。
2. [Hard Negative 生成]：撰写一段逻辑相关但无法回答该 Query 的负样本段落。
   - 要求：在方法细节或实验结论上与 Query 产生细微偏差。
   - 语言约束：负样本的语言类型必须与原始文本块（Positive）保持完全一致。

【数据规范与转义要求】：
1. 所有的反斜杠 `\` 必须进行双重转义（例如：输出 `\\\\alpha` 替代 `\\alpha`），以确保符合 JSON 解析标准。
2. 严禁在字符串内部直接换行，所有换行符须转换为 `\\n` 标识。

【输出格式要求】：
仅输出符合以下结构的标准 JSON 对象：
{
    "query": "检索问题",
    "positive": "原始正样本",
    "hard_negative": "构造的负样本"
}"""

def generate_triplet_for_chunk(chunk_text: str) -> dict:
    """调用语言模型生成训练三元组并执行结构化解析。"""
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"处理目标文本块内容：\n{chunk_text}")
    ]
    
    for attempt in range(3):
        try:
            response = LLM_DATA_GENERATOR.invoke(messages)
            raw_text = response.content.strip()
            
            # 1. 文本预处理：清理 Markdown 标识符
            if raw_text.startswith("```json"): 
                raw_text = raw_text[7:]
            if raw_text.startswith("```"): 
                raw_text = raw_text[3:]
            if raw_text.endswith("```"): 
                raw_text = raw_text[:-3]
            raw_text = raw_text.strip()
            
            # 2. 结构化解析：支持非严格控制字符解析
            try:
                triplet = json.loads(raw_text, strict=False)
            except json.decoder.JSONDecodeError:
                # 3. 容错逻辑：针对未转义的 LaTeX 公式执行正则修复
                raw_text_fixed = re.sub(r'(?<!\\)\\(?!["\\/bfnrt])', r'\\\\', raw_text)
                triplet = json.loads(raw_text_fixed, strict=False)
            
            # 4. 完整性校验与原文回填
            if "query" in triplet and "positive" in triplet and "hard_negative" in triplet:
                triplet['positive'] = chunk_text 
                return triplet
                
        except Exception as e:
            print(f"[Generator Error] 第 {attempt+1} 次解析失败: {e}")
            
    return None

if __name__ == "__main__":
    print("[Status] 启动批量离线数据蒸馏流程...")
    
    # 定义文献源目录（默认读取 Markdown 与文本文件）
    papers_dir = "./md" 
    file_paths = glob.glob(os.path.join(papers_dir, "*.md")) + glob.glob(os.path.join(papers_dir, "*.txt"))
    
    if not file_paths:
        print(f"[Error] 目录 {papers_dir} 下未发现有效文献资源。")
        exit()

    # 初始化文本递归切分组件
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    
    all_chunks = []
    for fp in file_paths:
        with open(fp, 'r', encoding='utf-8') as f:
            content = f.read()
            chunks = text_splitter.split_text(content)
            all_chunks.extend(chunks)
            
    print(f"[Status] 文献读取完成。文件总数: {len(file_paths)}，提取语义片段: {len(all_chunks)}")
    print("[Status] 正在调用推理引擎执行合成任务...\n")

    output_file = "eeg_domain_triplets_large.csv"
    dataset = []
    
    for i, chunk in enumerate(all_chunks):
        # 过滤低质量文本片段
        if len(chunk.strip()) < 50:
            continue
            
        print(f"(Process) 处理进度: {i+1}/{len(all_chunks)}")
        triplet = generate_triplet_for_chunk(chunk)
        
        if triplet:
            dataset.append(triplet)
            print(f"[Success] 生成 Query: {triplet['query']}")
            
            # 执行周期性数据持久化，防止内存溢出或进程中断导致数据丢失
            if len(dataset) % 5 == 0:
                pd.DataFrame(dataset).to_csv(output_file, index=False, encoding='utf-8-sig')
                
    # 完成全量数据持久化
    if dataset:
        pd.DataFrame(dataset).to_csv(output_file, index=False, encoding='utf-8-sig')
        print(f"\n[Status] 数据蒸馏任务已结束。总计生成 {len(dataset)} 条训练样本，输出路径: {output_file}")