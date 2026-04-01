import streamlit as st
import re
import uuid
from langchain_core.messages import HumanMessage
from core.multi_agent_core import build_multi_agent_system

# ==========================================
# 1. 页面基础配置：学术沉浸式布局
# ==========================================
st.set_page_config(page_title="ScholarRAG - Academic Research Assistant", layout="wide")

# CSS：优化界面视觉，采用严谨的学术配色方案
st.markdown("""
<style>
/* 隐藏 Streamlit 默认冗余组件 */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}
.stDeployButton {display:none;}

/* 学术风格标题设计 */
.scholar-title {
    font-size: 2.2rem;
    font-weight: 600;
    color: #1A237E;
    margin-bottom: 25px;
    padding-top: 10px;
    border-bottom: 2px solid #E0E0E0;
}

/* 布局间距优化 */
.block-container {
    padding-top: 2rem !important;
}

/* 消息框字体微调 */
.stChatMessage {
    font-family: "Inter", -apple-system, sans-serif;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# 2. 系统状态与单例初始化
# ==========================================
st.markdown('<div class="scholar-title">ScholarRAG 学术文献分析与检索系统</div>', unsafe_allow_html=True)

# 初始化多智能体中枢单例
if "agent_system" not in st.session_state:
    st.session_state.agent_system = build_multi_agent_system()

# 初始化对话历史记录
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# 初始化会话唯一线程标识符 (用于多轮对话记忆持久化)
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

# ==========================================
# 3. 历史对话流渲染
# ==========================================
for msg in st.session_state.chat_history:
    role_label = "User" if msg["role"] == "user" else "Assistant"
    with st.chat_message(msg["role"]):
        st.markdown(f"**{role_label}:** {msg['content']}")

# ==========================================
# 4. 核心交互逻辑与流式反馈
# ==========================================
if user_input := st.chat_input("请输入学术查询指令 (如：总结 D:\\papers 下的文献内容)..."):
    
    # 记录用户提问
    st.session_state.chat_history.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(f"**User:** {user_input}")

    # 执行 Agent 推理逻辑
    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        full_response = ""
        
        with st.spinner('系统正在处理任务规划与知识检索...'):
            try:
                # 构造包含 thread_id 的执行配置
                inputs = {"messages": [HumanMessage(content=user_input)]}
                config = {
                    "configurable": {"thread_id": st.session_state.thread_id},
                    "recursion_limit": 20
                }
                
                # 遍历状态图执行节点
                for event in st.session_state.agent_system.stream(inputs, config):
                    for node_name, node_state in event.items():
                        # 过滤路由中枢的决策信息，仅展示专家节点的输出结果
                        if node_name != "Supervisor":
                            raw_reply = node_state['messages'][-1].content
                            
                            # 输出净化：通过正则表达式剔除内部协议前缀
                            clean_reply = re.sub(r'\[.*?Result\]:\s*\n*', '', raw_reply).strip()
                            
                            if clean_reply:
                                full_response += f"{clean_reply}\n\n"
                                response_placeholder.markdown(f"**Assistant:** {full_response}")
                
                # 若未获取到实质性回复，执行反馈兜底
                if not full_response:
                    full_response = "任务已执行完毕，未发现可输出的特定结果。"
                    response_placeholder.markdown(f"**Assistant:** {full_response}")
                            
            except Exception as e:
                error_msg = f"系统运行时异常: {str(e)}"
                full_response += f"**[Runtime Error]**: {error_msg}"
                response_placeholder.markdown(full_response)
        
        # 将回答持久化至历史会话
        st.session_state.chat_history.append({"role": "assistant", "content": full_response.strip()})