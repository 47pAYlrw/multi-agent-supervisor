"""
2026-12-03 作业：多 Agent 主从模式 ——「离谱侦探社」

结构：
    START -> boss（探长：只派活、结案）
              ├─ forensics   法医：物证分析
              ├─ informant   线人：打听传闻和动机
              ├─ deducer     推理狂：把线索串成结论
              └─ finalize    探长结案
    角色干完都回 boss，互相不直连（主从）。
"""

import os
from operator import add
from typing import Annotated, TypedDict

from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph


# 1. 模型（本地 ollama）
llm = ChatOllama(
    # os.getenv 配置，用环境变量换模型/地址
    model=os.getenv("OLLAMA_MODEL", "qwen3.5:9b"),
    base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
    temperature=0,
    # 关思考链：qwen3.5 默认开 thinking，一次路由调用 226 秒，关掉 2.8 秒
    reasoning=False,
)


# 2. 探长的调度链：提示词 -> JSON 模式模型 -> 解析
#    不用 with_structured_output：9b 在 function-calling 的枚举字段上会"想对了填错"
boss_llm = ChatOllama(
    model=os.getenv("OLLAMA_MODEL", "qwen3.5:9b"),
    base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
    temperature=0,
    reasoning=False,
    format="json",    # ollama 语法约束，保证输出是合法 JSON
)


# 3. 状态（侦探社共享的一块案情白板）
class State(TypedDict):
    case: str
    notes: Annotated[list[str], add]  # add：各角色 return 的列表追加，不覆盖
    next_role: str
    rounds: int
    report: str


MAX_ROUNDS = 6  # 轮数兜底，防止小模型反复派同一个人


# 4. 主控节点（探长）
BOSS_PROMPT = """你是「离谱侦探社」的探长，自己不查案，只负责派活和结案。

案子：{case}

侦探社已经查到的（每条开头有 [标签]，表示是谁查的）：
{notes}

可选的下一个节点：
- forensics：法医，做物证分析
- informant：线人，去打听传闻和动机
- deducer：推理狂，把线索串成结论
- finalize：结案，写结案报告

调度规则（固定流水线，照做就行）：
固定顺序：forensics（法医）-> informant（线人）-> deducer（推理狂）-> finalize（结案）

怎么判断下一步派谁：
1. 看 notes 里的 [标签]，找到第一个还没出场的角色，就派他
2. 三个角色都出过场 -> 派 finalize
3. 如果案子根本不需要调查（比如只是随便问一句）-> 直接 finalize

对照表：
notes 为空                        -> forensics
notes 已有 [法医]                  -> informant
notes 已有 [法医] [线人]           -> deducer
notes 已有 [法医] [线人] [推理狂]  -> finalize

示例 A
notes：（空）
案子：冰箱里的酸奶不见了，现场有勺子和口红印
输出：{{"next": "forensics", "reason": "先验物证"}}

示例 B
notes：[法医] 勺子上的口红印是西瓜味的……
案子：同上
输出：{{"next": "informant", "reason": "物证有了，去打听谁来过"}}

示例 C
notes：[法医] …… / [线人] 隔壁老王昨晚来借过酱油……
案子：同上
输出：{{"next": "deducer", "reason": "线索齐了，开始推理"}}

示例 D
notes：[法医] …… / [线人] …… / [推理狂] 真凶是……
案子：同上
输出：{{"next": "finalize", "reason": "结论已出，结案"}}"""

# {case} {notes} 是变量；{{ }} 是转义写法，渲染成字面的花括号
BOSS_CHAIN_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", "你是侦探社的调度系统，只输出 JSON，不输出任何解释。"),
        (
            "human",
            BOSS_PROMPT
            + "\n\n严格按这个格式输出一行 JSON：\n"
            '{{"next": "forensics 或 informant 或 deducer 或 finalize", "reason": "不超过30字"}}',
        ),
    ]
)

boss_chain = BOSS_CHAIN_PROMPT | boss_llm | JsonOutputParser()

# 每个角色在 notes 里的标签，用来判断"这个人出过场没有"
ROLE_DONE_TAGS = {
    "forensics": "[法医]",
    "informant": "[线人]",
    "deducer": "[推理狂]",
}


def boss(state: State) -> State:
    notes_text = "\n".join(state["notes"]) if state["notes"] else "（还没有任何线索）"

    # 一次 JSON 调用，拿到 {"next": ..., "reason": ...}
    decision = boss_chain.invoke({"case": state["case"], "notes": notes_text})

    # 兜底一：模型给了非法值就按结案处理，别让图崩掉
    next_role = decision.get("next", "finalize")
    if next_role not in {"forensics", "informant", "deducer", "finalize"}:
        next_role = "finalize"
    reason = decision.get("reason", "")

    # 兜底二：每个角色只派一次。9b 会反复派同一个人，
    # 按 notes 里的标签做守卫，重复派就强制结案
    tag = ROLE_DONE_TAGS.get(next_role)
    if tag and tag in notes_text:
        reason = f"{tag.strip('[]')}已经查过了，结案"
        next_role = "finalize"

    print(f"[探长] 第 {state['rounds'] + 1} 轮 -> {next_role}（{reason}）")
    return {"next_role": next_role, "rounds": state["rounds"] + 1}


# 5. 三个角色（人设 + 公共调用）
#    人设只在这里维护一次的另一个原因：agent_as_tool.py 会 import 这三个常量
FORENSICS_SYSTEM = (
    "你是侦探社的法医，只做物证分析。用一本正经的刑侦口吻报告物证检验结果，"
    "可以幽默地夸张，但只说物证，不推理、不结案。150 字以内。"
)
INFORMANT_SYSTEM = (
    "你是街头的线人，只负责打听消息。用市井气、爱八卦的口吻报告你打听到的传闻和动机，"
    "可以添油加醋，但要给出有用的信息，不推理、不结案。150 字以内。"
)
DEDUCER_SYSTEM = (
    "你是侦探社的推理狂，只负责推理。把物证和传闻串成一条逻辑链，"
    "大胆给出结论和依据，不写结案报告。150 字以内。"
)


# 抽出"一次角色调用"：节点版和工具版（agent_as_tool.py）共用，
# 保证"节点里的法医"和"工具里的法医"是同一个人
def run_role(system: str, user: str) -> str:
    prompt = ChatPromptTemplate.from_messages(
        [("system", system), ("human", "{user}")]
    )
    return (prompt | llm).invoke({"user": user}).content


def _run_role(state: State, system: str, label: str) -> State:
    """把 run_role 接进图节点：拼输入、拿输出、写进 notes"""
    notes_text = "\n".join(state["notes"]) if state["notes"] else "（无）"
    user = (
        f"案子：{state['case']}\n\n"
        f"侦探社已有的线索：\n{notes_text}\n\n"
        "只完成你的本职工作，输出你的发现。"
    )
    out = run_role(system, user)

    preview = out if len(out) <= 120 else out[:120] + "..."
    print(f"[{label}] {preview}")
    return {"notes": [f"[{label}] {out}"]}


def forensics(state: State) -> State:
    return _run_role(state, FORENSICS_SYSTEM, "法医")


def informant(state: State) -> State:
    return _run_role(state, INFORMANT_SYSTEM, "线人")


def deducer(state: State) -> State:
    return _run_role(state, DEDUCER_SYSTEM, "推理狂")


# 6. 结案节点：探长写结案报告
def finalize(state: State) -> State:
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "你是「离谱侦探社」的探长，正在写结案报告。"
                "语气淡定，带一点黑色幽默，100 字以内，不要提团队分工，不要罗列过程。",
            ),
            ("human", "案子：{case}\n\n侦探社查到的：\n{notes}\n\n请写结案报告。"),
        ]
    )
    notes_text = "\n".join(state["notes"]) if state["notes"] else "（无）"
    out = (prompt | llm).invoke({"case": state["case"], "notes": notes_text}).content

    print("[探长] 结案，报告出炉")
    return {"report": out}


# 7. 条件边：探长说了算
def route_from_boss(state: State) -> str:
    # 轮数超上限，不管探长想派谁都强制结案
    if state["rounds"] >= MAX_ROUNDS:
        print("[探长] 查太久了，强制结案")
        return "finalize"
    return state["next_role"]


# 8. 构图
builder = StateGraph(State)

builder.add_node("boss", boss)
builder.add_node("forensics", forensics)
builder.add_node("informant", informant)
builder.add_node("deducer", deducer)
builder.add_node("finalize", finalize)

builder.add_edge(START, "boss")
builder.add_conditional_edges(
    "boss",
    route_from_boss,
    ["forensics", "informant", "deducer", "finalize"],
)

# 所有角色干完都回探长（主从结构的关键：不互相直连）
for role in ("forensics", "informant", "deducer"):
    builder.add_edge(role, "boss")

builder.add_edge("finalize", END)

graph = builder.compile()


# 9. 入口
def run():
    print("离谱侦探社（输入 exit 退出）")
    while True:
        case = input("\n把案子交给侦探社：").strip()
        if case.lower() in {"exit", "quit", "q"}:
            break
        if not case:
            continue

        result = graph.invoke(
            {
                "case": case,
                "notes": [],
                "next_role": "",
                "rounds": 0,
                "report": "",
            }
        )
        print("\n=== 结案报告 ===")
        print(result["report"])


if __name__ == "__main__":
    run()
