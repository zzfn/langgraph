from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_openai import ChatOpenAI
import os
from dotenv import load_dotenv

# 加载 .env 文件中的环境变量
load_dotenv()

# 1. 定义状态（State）：这是工作流中共享的数据中心[3](@ref)
class State(TypedDict):
    # 使用 `Annotated` 定义如何更新状态字段。`add_messages` 表示追加消息，而不是覆盖[3](@ref)。
    messages: Annotated[list, add_messages]

# 初始化大模型
llm = ChatOpenAI(model="deepseek/deepseek-chat-v3.1", api_key=os.getenv("OPENAI_API_KEY"))

# 2. 定义节点函数：这是实际执行任务的单元[1,4](@ref)。
def chatbot_node(state: State):
    # 调用模型，传入当前的对话历史
    response = llm.invoke(state["messages"])
    # 返回更新后的状态（这里会将AI的回复追加到消息列表中）
    return {"messages": [response]}

# 3. 构建图（Graph）：定义工作流的结构[1](@ref)
workflow = StateGraph(State)  # 创建一个状态图，并指定状态结构

# 4. 添加节点（Node）并将其命名为 "assistant"
workflow.add_node("assistant", chatbot_node)

# 5. 添加边（Edge）：定义节点的执行顺序[1](@ref)
workflow.add_edge(START, "assistant")  # 从开始节点指向 "assistant" 节点
workflow.add_edge("assistant", END)    # 从 "assistant" 节点指向结束节点

# 编译图，使其成为可执行对象
graph = workflow.compile()

# 运行图！
inputs = {"messages": [{"role": "user", "content": "你好，请简单介绍一下你自己。"}]}
result = graph.invoke(inputs)
print("AI回复：", result['messages'][-1].content)