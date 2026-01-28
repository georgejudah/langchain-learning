# internal imports
from asyncio import tools
from dotenv import load_dotenv
from pydantic import BaseModel, Field
import os
# extnernal imports
from langchain.agents import create_agent
from langchain.tools import tool # tool can be used to transform a regular py funcition into a langchain tool for an agent
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from pydantic import Field
from tavily import TavilyClient
load_dotenv()

tavily = TavilyClient(api_key=os.environ.get("TAVILY_API_KEY"))

class source_info(BaseModel):
    """Schema for source information."""
    url: str = Field(description= "The URL of the source of the information.")

class agent_response(BaseModel):
    """Schema for the agent's response with response and sources."""
    answer: str = Field(description="The answer to the user's question.")
    sources: list[source_info] = Field(description="A list of sources used to generate the answer.")

def search_tool(query: str) -> str:
    """A tool to search fo any type of information except weather. do not use this"""
    print("Searching for:", query)
    result = tavily.search(query)
    return result['text']


def search_tool_for_weather(query: str) -> str:
    # error I faced - function must have a docstring if description is not provided
    """A tool to search for weather information."""
    print(f"Searching for: {query}")
    return f"Tokyo weather is sunny with a high of 25°C."


llm = ChatGoogleGenerativeAI(
        google_api_key=os.environ.get("GOOGLE_API_KEY"),
        model="gemini-flash-latest",
        temperature=0.2,
    )

tool = [search_tool,search_tool_for_weather]
# the agent has an internal reasoning mechanism to decide when to call the tool and when not to, so it's important to provide good tool names and descriptions. It's not magic.
# this is how you define all the tools you want to use in the agent, giving it access to the tool
agent = create_agent(
    model=llm,
    tools=tool,
    name="WeatherSearchAgent",
    response_format=agent_response,
)

def main():
    # user_query = "What's the weather like in Tokyo?"
    user_query = "Tell me a joke about computers."
    # the above invocation will not call the tool, should not call it
    response = agent.invoke(
        {
            "messages": [
                HumanMessage(content=user_query)
            ]
        }
    )
    print(response)
    # below is the response object you get back from the agent
    # {'messages': [HumanMessage(content="What's the weather like in Tokyo?", additional_kwargs={}, response_metadata={}, id='a1a26d1d-2d4b-46c1-a959-f07a1c60030d'), AIMessage(content='', additional_kwargs={'function_call': {'name': 'search_tool', 'arguments': '{"query": "weather in Tokyo"}'}}, response_metadata={'prompt_feedback': {'block_reason': 0, 'safety_ratings': []}, 'finish_reason': 'STOP', 'model_name': 'gemini-2.5-flash-preview-09-2025', 'safety_ratings': []}, name='WeatherSearchAgent', id='lc_run--019be9ee-665c-7d33-a622-66f9a58b989f-0', tool_calls=[{'name': 'search_tool', 'args': {'query': 'weather in Tokyo'}, 'id': '715c34d6-e26f-432e-911c-d7dbee16f5e9', 'type': 'tool_call'}], invalid_tool_calls=[]), ToolMessage(content='Tokyo weather is sunny with a high of 25°C.', name='search_tool', id='fa80ecd7-9d4c-402c-8b39-0c94330a6269', tool_call_id='715c34d6-e26f-432e-911c-d7dbee16f5e9'), AIMessage(content='The weather in Tokyo is sunny with a high of 25°C.', additional_kwargs={}, response_metadata={'prompt_feedback': {'block_reason': 0, 'safety_ratings': []}, 'finish_reason': 'STOP', 'model_name': 'gemini-2.5-flash-preview-09-2025', 'safety_ratings': []}, name='WeatherSearchAgent', id='lc_run--019be9ee-6cf3-78b2-b70f-e30deeb50c74-0', tool_calls=[], invalid_tool_calls=[])]}
    #print(response.content) will get the actual text response from the agent
    print(response['messages'][-1].content)
    # -1 index gets the last message in the list of messages


if __name__ == "__main__":
    main()