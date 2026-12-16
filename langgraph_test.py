from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langgraph.graph import StateGraph, MessagesState, START
from langgraph.prebuilt import ToolNode, tools_condition
from ddgs import DDGS



# 1. Temporary project database
projects = {
    "helicopter_mpc": {
        "name": "2-DOF Helicopter MPC",
        "technologies": ["MATLAB", "Simulink", "qpOASES"],
        "methods": ["Linear MPC", "Kalman filtering"],
        "type": "Academic project"
    },
    "industrial_iot": {
        "name": "Industrial IoT Temperature Control",
        "technologies": ["Python", "MQTT", "Raspberry Pi", "Azure"],
        "type": "Academic project"
    }
}


# 2. Define the tool
@tool
def get_project(project_id: str) -> dict:
    """Retrieve verified information about an engineering project.

    Args:
        project_id: Project identifier, such as helicopter_mpc
            or industrial_iot.
    """
    return projects.get(
        project_id,
        {"error": "Project not found"}
    )


@tool
def web_search(query: str) -> str:
    """Search the public internet for current information.

    Args:
        query: The search query.
    """
    try:
        results = DDGS().text(
            query,
            max_results=3
        )

        if not results:
            return "No search results found."

        formatted = []

        for result in results:
            formatted.append(
                f"Title: {result.get('title', '')}\n"
                f"URL: {result.get('href', '')}\n"
                f"Summary: {result.get('body', '')}"
            )

        return "\n\n".join(formatted)

    except Exception as error:
        return f"Web search failed: {error}"


# 3. Connect to local Qwen
llm = ChatOllama(
    model="qwen3.5:4b",
    temperature=0,
    num_ctx=4096,
    reasoning=True
)

tools = [get_project, web_search]
llm_with_tools = llm.bind_tools(tools)


# 4. Define the agent node
def agent_node(state: MessagesState):
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}


# 5. Build the LangGraph workflow
builder = StateGraph(MessagesState)

builder.add_node("agent", agent_node)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "agent")

builder.add_conditional_edges(
    "agent",
    tools_condition
)

builder.add_edge("tools", "agent")

graph = builder.compile()


# 6. Run the chatbot interactively
def get_user_input():
    """Get user input from terminal."""
    return input("👤 You: ")

print("\n" + "="*60)
print("🤖 Engineering Career Assistant")
print("="*60)
print("Type your message and press Enter. Press Ctrl+C to exit.")
print("="*60 + "\n")

messages = []
max_messages = 10  # Prevent memory issues if user sends too many messages

while True:
    try:
        user_input = get_user_input()
        
        if not user_input or user_input.lower() in ['quit', 'exit', 'bye', 'goodbye']:
            print("\n👋 Thanks for chatting! Goodbye!")
            break
        
        # Add user message to conversation
        messages.append({"role": "user", "content": user_input})
        
        # Limit number of messages in conversation
        if len(messages) > max_messages:
            # Remove oldest message
            messages.pop(0)
        
        print("-" * 40)
        response = graph.invoke({
            "messages": messages
        })
        
        # Get the last assistant response
        assistant_response = response["messages"][-1].content
        
        # Print response (formatted if it contains tool results)
        print("🤖 Assistant:")
        print(assistant_response)
        print("-" * 40)
        
    except KeyboardInterrupt:
        print("\n\nGoodbye! 😊")
        break