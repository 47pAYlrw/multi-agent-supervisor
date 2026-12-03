"""
多 Agent 作为子图节点（父子共享 state）+ 数据库持久化检查点

结构：
    START -> intake（接待） -> detective（supervisor_graph.py 的整张图） -> wrap（归档） -> END

检查点后端（环境变量 CHECKPOINT_BACKEND 切换）：
- redis（默认）：本机 Docker 容器 redis，127.0.0.1:6379
- mysql：本机 MySQL，库 langgraph，密码从 MYSQL_PASSWORD 读（不入代码）

不传 checkpointer 就是纯内存版（模块级 graph），传了就是持久化版。
"""

import os
from typing import Annotated

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

# 侦探社的 State 和编译好的子图
from supervisor_graph import State as DetectiveState
from supervisor_graph import graph as detective_subgraph


REDIS_URL = os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0")

# MySQL 密码不写死：跑之前 set MYSQL_PASSWORD=xxx
MYSQL_DB = {
    "host": os.getenv("MYSQL_HOST", "127.0.0.1"),
    "port": int(os.getenv("MYSQL_PORT", "3306")),
    "user": os.getenv("MYSQL_USER", "root"),
    "password": os.getenv("MYSQL_PASSWORD", ""),
    "database": os.getenv("MYSQL_DATABASE", "langgraph"),
    "autocommit": True,
}


# 1. 父图的 State：继承侦探社的 State，再加一个 messages
class ParentState(DetectiveState):
    messages: Annotated[list, add_messages]


# 2. 父图节点
def intake(state: ParentState) -> ParentState:
    """接待：把用户最新一句话登记成案子，清空上一轮的查案记录"""
    user_text = state["messages"][-1].content
    print(f"[接待] 立案：{user_text}")
    return {
        "case": user_text,
        "notes": [],
        "next_role": "",
        "rounds": 0,
        "report": "",
    }


def wrap(state: ParentState) -> ParentState:
    """归档：把结案报告写回对话，顺手统计子图留下的线索"""
    report = state["report"]
    clue_count = len(state["notes"])
    print(f"[归档] 子图留下了 {clue_count} 条线索，父节点直接读到了")
    return {"messages": [AIMessage(content=f"【结案报告】{report}")]}


# 3. 检查点后端工厂：redis / mysql 二选一
#    工厂函数 + 直接构造，方便切换后端
def make_checkpointer(backend: str):
    if backend == "mysql":
        import pymysql
        from langgraph.checkpoint.mysql.pymysql import PyMySQLSaver

        # 密码含 @ 时 URL 串会被 urlparse 拆错，直接传连接对象最稳
        conn = pymysql.connect(**MYSQL_DB)
        saver = PyMySQLSaver(conn)
    else:
        from langgraph.checkpoint.redis import RedisSaver

        saver = RedisSaver(redis_url=REDIS_URL)

    saver.setup()  # 建索引/建表
    return saver


# 4. 构图函数：checkpointer 决定内存版还是持久化版
#    包成函数方便传不同后端
def build_graph(checkpointer=None):
    builder = StateGraph(ParentState)

    builder.add_node("intake", intake)
    builder.add_node("detective", detective_subgraph)  # 子图就是普通节点，不是工具
    builder.add_node("wrap", wrap)

    builder.add_edge(START, "intake")
    builder.add_edge("intake", "detective")
    builder.add_edge("detective", "wrap")
    builder.add_edge("wrap", END)

    return builder.compile(checkpointer=checkpointer)


graph = build_graph()  # 模块级：默认内存版


# 5. 入口：持久化演示（默认 redis，set CHECKPOINT_BACKEND=mysql 切 MySQL）
def run():
    backend = os.getenv("CHECKPOINT_BACKEND", "redis")
    print(f"[检查点后端] {backend}")

    case = "外卖鸡翅少了三根。外卖盒放在门口，室友说他没看见，但他嘴角有油。帮我抓出真凶。"
    config = {"configurable": {"thread_id": f"detective-{backend}-demo"}}

    # 第一次：挂数据库查案，整个流程的状态写进去
    graph_db = build_graph(make_checkpointer(backend))
    result = graph_db.invoke(
        {
            "messages": [HumanMessage(content=case)],
            "case": "",
            "notes": [],
            "next_role": "",
            "rounds": 0,
            "report": "",
        },
        config,
    )

    print("--- 结案报告 ---")
    print(result["messages"][-1].content)

    # 新开一个连接：验证历史确实存在数据库里
    graph_reopen = build_graph(make_checkpointer(backend))
    snapshots = list(graph_reopen.get_state_history(config))
    print(f"\n[持久化验证] 新连接读出 {len(snapshots)} 个检查点")

    latest = snapshots[0].values
    print(f"[持久化验证] 最新状态里的案子：{str(latest.get('case', ''))[:30]}...")
    print(f"[持久化验证] 最新状态里的线索数：{len(latest.get('notes', []))}")


if __name__ == "__main__":
    run()
