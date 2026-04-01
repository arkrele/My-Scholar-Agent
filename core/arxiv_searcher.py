import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
import logging
import httpx  
import re     
from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv()
logger = logging.getLogger(__name__)

def parse_cn_num(text: str) -> int:
    """解析中文数字或字符串形式的数字。"""
    cn_map = {'一':1, '两':2, '二':2, '三':3, '四':4, '五':5, '六':6, '七':7, '八':8, '九':9, '十':10}
    return int(text) if text.isdigit() else cn_map.get(text, 3)

class ArxivSearcher:
    def __init__(self):
        self.base_url = 'http://export.arxiv.org/api/query?'
        self.namespace = {'atom': 'http://www.w3.org/2005/Atom'}
        
        self.llm_client = OpenAI(
            api_key=os.environ.get("OPENAI_API_KEY"), 
            base_url=os.environ.get("OPENAI_API_BASE"),
            http_client=httpx.Client(timeout=40.0) 
        )

    def _think_and_translate(self, natural_language_query: str) -> str:
        """提取自然语言指令中的学术关键词并执行英文翻译。"""
        try:
            response = self.llm_client.chat.completions.create(
                model="Qwen/Qwen2.5-7B-Instruct",
                messages=[
                    {"role": "system", "content": "提取用户输入中的核心学术研究主题，并翻译为2到3个精准的英文学术关键词。仅输出关键词内容，无需其他说明。"},
                    {"role": "user", "content": natural_language_query}
                ],
                temperature=0.1
            )
            # 从 LLM API 响应中提取第一个候选回答对象
            # response.choices: 包含多个候选回答的列表（List[Choice]）
            # [0]: 获取排序第一的候选项（通常质量最高）
            # 返回：Choice 对象，包含 message、finish_reason 等属性
            return response.choices[0].message.content.strip()#获取第一个候选回答
        except Exception as e:
            logger.error(f"[Translation Error] 关键词提取失败: {e}")
            return natural_language_query

    def _synthesize_results(self, user_instruction: str, raw_papers: list) -> str:
        """整合检索结果并执行结构化总结。"""
        logger.info("[Synthesizer] 正在执行文献核心思想提取...")
        
        context = ""
        for i, p in enumerate(raw_papers, 1):
            context += f"文献 {i}:\nTitle: {p['title']}\nAbstract: {p['summary']}\nPDF: {p['pdf_url']}\n\n"
            
        try:
            response = self.llm_client.chat.completions.create(
                model="Qwen/Qwen2.5-7B-Instruct", 
                messages=[
                    {
                        "role": "system", 
                        "content": (
                            "你是一个专业的学术文献分析助手。你的任务是根据提供的英文论文摘要进行结构化总结。\n"
                            "【任务要求】：\n"
                            "根据用户的指令，用精炼的学术语言总结：该研究拟解决的核心问题及其提出的主要方法。\n\n"
                            "【生成约束】：\n"
                            "1. 仅基于提供的源文献数据进行总结，不得编造额外内容。\n"
                            "2. 总结内容需简明扼要，控制在两句以内。\n"
                            "3. 严禁重复输出相同信息。\n\n"
                            "【格式规范】：\n"
                            "- 场景 A：若用户要求提供链接，格式为：文献 [序号] 核心思想：[总结] PDF 链接：[链接]\n"
                            "- 场景 B：若用户未要求链接，严禁输出 URL。"
                        )
                    },
                    {
                        "role": "user", 
                        "content": f"【用户指令】：{user_instruction}\n\n【源文献摘要数据】：\n{context}"
                    }
                ],
                temperature=0.1
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logger.error(f"[Synthesizer Error] 总结生成失败: {e}")
            return "[Error] 系统无法完成结果格式化。"

    def search_papers(self, query: str, max_results: int = 3) -> str: 
        """执行 Arxiv 平台文献检索与分析流。"""
        logger.info(f"[Searcher] 启动 Arxiv 检索流，指令: {query}")

        # 使用正则表达式从查询文本中提取用户期望的文献数量
        # 匹配模式说明：
        #   (\d+|一 | 两 | 二 |...|十): 捕获组 1，匹配阿拉伯数字或中文数字
        #   \s*: 匹配 0 个或多个空白字符（空格、制表符等）
        #   (?:篇 | 个 | 条 |papers?): 非捕获组，匹配量词（中英文均可）
        #   re.IGNORECASE: 忽略大小写标志，使'Papers'和'papers'等价匹配
        # 返回值：匹配成功时返回 Match 对象，失败时返回 None
        match = re.search(r'(\d+|一|两|二|三|四|五|六|七|八|九|十)\s*(?:篇|个|条|papers?)', query, re.IGNORECASE)
        if match:
            extracted_num = parse_cn_num(match.group(1))
            max_results = min(extracted_num, 15)
            logger.info(f"[Searcher] 识别到数量参数，设定检索量为: {max_results}")
        else:
            logger.info(f"[Searcher] 未识别到数量参数，采用默认检索量: {max_results}")

        smart_query = self._think_and_translate(query)
        logger.info(f"[Searcher] 提取检索关键词: {smart_query}")
        
        try:
            # urllib.parse.quote(): 对字符串进行 URL 编码，处理特殊字符（如空格、中文）
            safe_query = urllib.parse.quote(smart_query)
            url = f"{self.base_url}search_query=all:{safe_query}&start=0&max_results={max_results}&sortBy=submittedDate&sortOrder=descending"
            
            response = urllib.request.urlopen(url, timeout=10.0).read()#atom形式数据
            root = ET.fromstring(response)#解析xml
            
            papers = []
            for entry in root.findall('atom:entry', self.namespace):
                title = entry.find('atom:title', self.namespace).text.replace('\n', ' ').strip()
                summary = entry.find('atom:summary', self.namespace).text.replace('\n', ' ').strip()
                paper_url = entry.find('atom:id', self.namespace).text
                
                pdf_url = ""
                for link in entry.findall('atom:link', self.namespace):
                    if link.attrib.get('title') == 'pdf':
                        pdf_url = link.attrib.get('href')
                        break
                if not pdf_url: pdf_url = paper_url.replace('/abs/', '/pdf/') + ".pdf"

                papers.append({"title": title, "summary": summary, "pdf_url": pdf_url})
            
            if not papers:
                return f"[Warning] 未能在 Arxiv 平台上匹配到与 '{smart_query}' 相关的学术文献。"
            
            return self._synthesize_results(query, papers)
            
        except urllib.error.URLError as e:
            return f"[Error] 访问 Arxiv 服务超时: {e}"
        except Exception as e:
            return f"[Error] 检索接口发生异常: {e}"