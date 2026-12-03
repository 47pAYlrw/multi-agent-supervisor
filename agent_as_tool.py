"""
多 Agent 包装成 Tool —— 三个角色 = 三个工具

结构：
    探长 agent（chatbot + tool_loop）
        ├─ call_forensics  法医：物证分析
        ├─ call_informant  线人：打听传闻和动机
        └─ call_deducer    推理狂：根据线索推理
    探长依次调三个工具，最后自己写结案报告。

依赖 supervisor_graph.py：角色人设（*_SYSTEM）和 run_role 从那边 import，不重复定义。
"""

import os
from typing import Annotated, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

# 复用 supervisor_graph.py 的角色人设和 run_role，保证节点版/工具版是同一批角色
from supervisor_graph import DEDUCER_SYSTEM, FORENSICS_SYSTEM, INFORMANT_SYSTEM, run_role


# 1. 探长的调度模型
llm = ChatOllama(
    model=os.getenv("OLLAMA_MODEL", "qwen3.5:9b"),  # 环境变量配置
    base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
    temperature=0,
    reasoning=False,  # 关思考链
)


# 2. 三个工具：每个工具 = 一个角色的完整调用
#    参数 = 探长能给这个角色的全部输入，返回值 = 角色的全部输出
@tool
def call_forensics(case: str) -> str:
    """派法医做物证分析。输入案发现场描述，返回物证检验结论。"""
    return run_role(FORENSICS_SYSTEM, f"案子：{case}")


@tool
def call_informant(case: str) -> str:
    """派线人去打听传闻和动机。输入案子描述，返回街头打听到的消息。"""
    return run_role(INFORMANT_SYSTEM, f"案子：{case}")


@tool
def call_deducer(case: str, evidence: str) -> str:
    """派推理狂做推理。输入案子和已有线索（物证+传闻），返回推理结论。
    evidence 要把前两个工具的完整结果拼进去，推理狂不共享对话历史。"""
    return run_role(DEDUCER_SYSTEM, f"案子：{case}\n\n已有线索：\n{evidence}")


TOOLS = [call_forensics, call_informant, call_deducer]


# 3. 探长 agent（父 agent，唯一有全局视野的角色）
BOSS_SYSTEM = """你是「离谱侦探社」的探长。你手下有三个专家，只能通过工具派活：
- call_forensics：法医，做物证分析
- call_informant：线人，打听传闻和动机
- call_deducer：推理狂，根据线索推理（要把它需要的前面线索传进去）

办案流程（按顺序）：
1. 先调 call_forensics，拿到物证分析
2. 再调 call_informant，拿到传闻
3. 把前面两份结果拼起来，调 call_deducer 拿到推理结论
4. 最后你自己写一份结案报告（100 字以内，淡定，带点黑色幽默），不要再调工具

调用工具时不要写解释或过程说明，直接调用。
如果用户只是闲聊或问简单问题，不调工具，直接回答。"""


class ChatState(TypedDict):
    messages: Annotated[list, add_messages]


def chatbot(state: ChatState) -> ChatState:
    """探长的大脑：决定调哪个专家，还是自己回答/结案"""
    messages = [SystemMessage(content=BOSS_SYSTEM)] + state["messages"]
    return {"messages": [llm_with_tools.invoke(messages)]}


def route(state: ChatState) -> str:
    """有工具调用就去执行，否则结束"""
    if state["messages"][-1].tool_calls:
        return "tools"
    return END


llm_with_tools = llm.bind_tools(TOOLS)
tool_node = ToolNode(TOOLS)

builder = StateGraph(ChatState)
builder.add_node("chatbot", chatbot)
builder.add_node("tools", tool_node)

builder.add_edge(START, "chatbot")
builder.add_conditional_edges("chatbot", route, ["tools", END])
builder.add_edge("tools", "chatbot")

graph = builder.compile()


# 4. 入口：两个对照测试
def run():
    questions = [
        "冰箱里最后一盒酸奶不见了，勺子上有口红印，猫一直盯着我看，帮我破案。",
        "用一句话夸夸我。",
    ]
    for q in questions:
        print("=" * 60)
        print("用户:", q)
        result = graph.invoke({"messages": [HumanMessage(content=q)]})

        # 回放这次调用了哪几个专家
        called = []
        for m in result["messages"]:
            for tc in getattr(m, "tool_calls", []) or []:
                called.append(tc["name"])
        print(f"[调用轨迹] {called}")
        print("--- 最终回答 ---")
        print(result["messages"][-1].content)


if __name__ == "__main__":
    run()
