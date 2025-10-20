import os
from typing import Annotated, TypedDict, Literal
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import create_react_agent, tools_condition, ToolNode
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()


# 1. 定义工具
@tool
def get_weather(city: str) -> str:
    """获取指定城市的天气信息"""
    # 这里是模拟实现，实际项目中可以调用天气API
    return f"{city}的天气：晴朗，25°C"


@tool
def calculator(expression: str) -> str:
    """计算数学表达式，例如：'2 + 3 * 4'"""
    try:
        result = eval(expression)  # 注意：生产环境中应使用更安全的方式
        return f"{expression} = {result}"
    except:
        return "计算表达式无效"


@tool
def get_current_time(timezone: str = "UTC") -> str:
    """获取指定时区的当前时间"""
    from datetime import datetime
    import pytz
    try:
        tz = pytz.timezone(timezone)
        current_time = datetime.now(tz).strftime("%Y-%m-%d %H:%M:%S")
        return f"{timezone}时间: {current_time}"
    except:
        return "不支持此时区"


# 2. 创建智能体
def create_tool_agent():
    llm = ChatOpenAI(model="gpt-3.5-turbo")
    tools = [get_weather, calculator, get_current_time]

    # 使用LangGraph预置方法创建智能体
    agent = create_react_agent(llm, tools)

    return agent


# 3. 运行工具智能体
def run_tool_agent():
    agent = create_tool_agent()

    print("🛠️ 工具智能体已启动! 我可以帮你：")
    print("  - 查询天气（例如：北京天气怎么样？）")
    print("  - 数学计算（例如：计算 123 * 456）")
    print("  - 查询时间（例如：现在东京时间是多少？）")
    print("输入 'quit' 退出\n")

    while True:
        try:
            user_input = input("🧑 你: ")
            if user_input.lower() in ["quit", "exit", "q"]:
                print("再见! 👋")
                break

            # 执行智能体
            result = agent.invoke({
                "messages": [{"role": "user", "content": user_input}]
            })

            # 打印完整对话过程
            for message in result['messages']:
                if message.role == "user":
                    print(f"🧑 你: {message.content}")
                elif message.role == "assistant":
                    print(f"🤖 助手: {message.content}")
                elif hasattr(message, 'tool_calls') and message.tool_calls:
                    for tool_call in message.tool_calls:
                        print(f"🛠️ 调用工具: {tool_call['name']}")

            print("-" * 50)

        except KeyboardInterrupt:
            print("\n再见! 👋")
            break
        except Exception as e:
            print(f"出错了: {e}")


# 4. 高级版本：自定义图结构（更细粒度控制）
def create_custom_tool_agent():
    """自定义图结构，提供更细粒度的控制"""
    from typing_extensions import TypedDict

    class AgentState(TypedDict):
        messages: Annotated[list, add_messages]

    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
    tools = [get_weather, calculator, get_current_time]
    llm_with_tools = llm.bind_tools(tools)

    # 构建自定义图
    graph_builder = StateGraph(AgentState)

    # 添加LLM节点
    def agent_node(state: AgentState):
        response = llm_with_tools.invoke(state["messages"])
        return {"messages": [response]}

    # 添加工具节点
    tool_node = ToolNode(tools)

    graph_builder.add_node("agent", agent_node)
    graph_builder.add_node("tools", tool_node)

    graph_builder.add_edge(START, "agent")

    # 添加条件边：根据LLM输出决定下一步
    graph_builder.add_conditional_edges(
        "agent",
        tools_condition,
    )

    # 工具执行后回到agent节点
    graph_builder.add_edge("tools", "agent")

    return graph_builder.compile()


def run_custom_agent():
    agent = create_custom_tool_agent()

    print("🎯 自定义工具智能体已启动!")
    print("这个版本会显示详细的决策过程...\n")

    config = {"recursion_limit": 10}  # 限制递归深度，防止无限循环

    while True:
        try:
            user_input = input("🧑 你: ")
            if user_input.lower() in ["quit", "exit", "q"]:
                break

            # 流式输出，可以看到思考过程
            for event in agent.stream(
                    {"messages": [{"role": "user", "content": user_input}]},
                    config=config
            ):
                for node_name, node_output in event.items():
                    if "messages" in node_output:
                        last_message = node_output["messages"][-1]
                        if hasattr(last_message, 'content') and last_message.content:
                            role = "🤖 思考" if node_name == "agent" else "🛠️ 结果"
                            print(f"{role}: {last_message.content}")
                        if hasattr(last_message, 'tool_calls') and last_message.tool_calls:
                            for tool_call in last_message.tool_calls:
                                print(f"🔧 调用工具: {tool_call['name']}({tool_call['args']})")

            print("-" * 50)

        except KeyboardInterrupt:
            break


if __name__ == "__main__":
    print("请选择运行模式:")
    print("1. 简单工具智能体")
    print("2. 高级自定义智能体（显示详细过程）")

    choice = input("请输入选择 (1 或 2): ")

    if choice == "2":
        run_custom_agent()
    else:
        run_tool_agent()