# basic boilderplate for a lanfguse gemr model agent that retrieves from a knowledge base
import os
from dotenv import load_dotenv
from pydantic import BaseModel

# external imports
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
# from tavily import TavilyClient
from langchain_pinecone import Pinecone
# from langchain_agents import create_agent
# from langchain_tools import tool  # tool can be used to transform a regular py funcition into a langchain tool for an agent

# we're planning to use the pinecone vector database as our knowledge base
# from langchain_vectorstores import Pinecone


# Goal: create an agent that can retrieve information from a knowledge base and answer user queries based on that information.
# Load the kb via text loader
# Splitting the text into chunks
# Creating embeddings and get vectors using OpenAI embeddings
# store the vectors in pinecone
load_dotenv()


def main():
    """This will the be the main orchestrater for this program calling the other functions as needed."""
    # Step 1: splitting the texts into chunks, but before that import the .text file from the same directory
    loader = TextLoader("sample-article.txt")
    document = loader.load()
    print("Document loaded:", document)
    print("Trying to split the document into chunks...")
    # Step 2: splitting the document into chunks
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
    # rule of thumb: chunk size should be small enough to fit into the context window of the model being used.
    texts = text_splitter.split_documents(document)
    embeddings = GoogleGenerativeAIEmbeddings(
        google_api_key=os.environ.get("GOOGLE_API_KEY"),
        model="models/text-embedding-004",
    )
    # for the model we have used, the dimenions in pinecone should be 768
    print("Creating vector store...")
    vector_store = Pinecone.from_documents(texts, embeddings, index_name="rag-demo-768")
    #doesn't work on py 3.14, so using chromadb or faissse insteadcd .
    





if __name__ == "__main__":
    main()