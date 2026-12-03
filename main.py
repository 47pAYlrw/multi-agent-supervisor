"""
多 Agent 主从模式 —— 直接运行这个文件

两种跑法，想跑哪个就把哪套的注释解除（默认跑模式 1）：

  模式 1：主从图     探长 + 三个角色节点，都在一张 StateGraph 里
                     （实现见 supervisor_graph.py）

  模式 2：三个工具   三个角色各包成一个 @tool，探长用 tool_loop 调度
                     （实现见 agent_as_tool.py）
"""

# ===== 模式 1：主从图 =====
from supervisor_graph import run
mode = "主从图（探长 + 三个角色节点）"

# ===== 模式 2：三个工具 =====
# from agent_as_tool import run
# mode = "三个工具（探长 + tool_loop 调度）"

print(f"[模式] {mode}")
run()
