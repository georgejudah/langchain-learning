# basic boilderplate for a lanfguse gemr model agent that retrieves from a knowledge base
import os
from py_compile import main
from dotenv import load_dotenv
from pydantic import BaseModel

# external imports
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from tavily import TavilyClient
from langchain_agents import create_agent
from langchain_tools import tool  # tool can be used to transform a regular py funcition into a langchain tool for an agent

# we're planning to use the pinecone vector database as our knowledge base
from langchain_vectorstores import Pinecone

load_dotenv()

def main():
    """This will the be the main orchestrater for this program calling the other functions as needed."""



if __name__ == "__main__":
    main()