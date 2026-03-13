from dotenv import load_dotenv
from langraph.graph import MessageState
from langraph.prebuild import ToolNode

from react import tools, llm

load_dotenv()

system_message = """You are a helpful assistant that can use tools to answer questions."""

def run_agent_reasoning(state: MessageState) -> MessageState:
    """ Run the aget's reasoning node, 
    """
    response = llm.invoke({"role": "system", "content": system_message}, *state["messages"])
    return ("messages", [response])

tool_node = ToolNode(tools)