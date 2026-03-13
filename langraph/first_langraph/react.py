from dotenv import load_dotenv
from langchain.tools import tool # tool can be used to transform a regular py funcition into a langchain tool for an agent
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tavily import TavilySearch


load_dotenv()
tavily_search = TavilySearch(api_key=os.environ.get("TAVILY_API_KEY"))


@tool
def triple(num: float) -> float:
    """A tool to triple a number."""
    return num * 3


tools = (TavilySearch(max_results=1, api_key=os.environ.get("TAVILY_API_KEY")), triple)

llm = ChatGoogleGenerativeAI(
        google_api_key=os.environ.get("GOOGLE_API_KEY"),
        model="gemini-flash-latest",
        temperature=0.2,
    )
