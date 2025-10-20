#!/usr/bin/env python3
"""
简单的 LangGraph 示例
"""

from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, END
from typing import Dict, Any, TypedDict


# 定义状态类型
class GraphState(TypedDict):
    messages: list[HumanMessage]
    history: list[dict]
    response: str
    input: str


# 定义节点函数
def start_node(state: GraphState) -> GraphState:
    """开始节点 - 处理用户输入"""
    user_input = state.get("input", "")
    return {
        "messages": [HumanMessage(content=f"用户说: {user_input}")],
        "history": state.get("history", []),
        "input": user_input
    }


def process_node(state: GraphState) -> GraphState:
    """处理节点 - 生成响应"""
    messages = state.get("messages", [])
    history = state.get("history", [])

    # 简单的响应逻辑
    last_message = messages[-1].content if messages else "没有输入"
    response = f"我收到了你的消息: {last_message}. 这是一个自动回复。"

    # 更新历史
    history.append({"input": last_message, "response": response})

    return {
        "messages": messages + [HumanMessage(content=response)],
        "response": response,
        "history": history
    }


def end_node(state: GraphState) -> GraphState:
    """结束节点 - 返回最终结果"""
    return {
        "final_response": state.get("response", "没有响应"),
        "history": state.get("history", []),
        "messages": state.get("messages", [])
    }


# 创建图
def create_graph() -> StateGraph:
    """创建并配置图"""
    workflow = StateGraph(GraphState)

    # 添加节点
    workflow.add_node("start", start_node)
    workflow.add_node("process", process_node)
    workflow.add_node("end", end_node)

    # 设置入口点
    workflow.set_entry_point("start")

    # 添加边
    workflow.add_edge("start", "process")
    workflow.add_edge("process", "end")
    workflow.add_edge("end", END)

    return workflow


# 创建图实例
graph = create_graph()

# 编译图
app = graph.compile()


# 测试函数
def test_graph():
    """测试图功能"""
    try:
        test_input = {"input": "你好，这是一个测试消息"}
        result = app.invoke(test_input)
        print("测试结果:", result)
    except Exception as e:
        print(f"测试失败: {e}")


if __name__ == "__main__":
    test_graph()