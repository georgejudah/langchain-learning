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


def document_ingestion():    
    """Function to ingest documents into the vector store."""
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
        model="models/gemini-embedding-001",
    )
    # for the model we have used, the dimenions in pinecone should be 768
    print("Creating vector store...")
    # vector_store = Pinecone.from_documents(texts, embeddings, index_name="rag-demo-768") --- IGNORE ---
    #rag-3072
    vector_store = Pinecone.from_documents(texts, embeddings, index_name="rag-3072")
    #doesn't work on py 3.14, so using chromadb or faissse insteadcd.
    print("Vector store created and documents ingested.")
    return vector_store

def format_documents(docs) -> str:
    """Function to format retrieved documents into a string."""
    formatted_docs = ""
    for i, doc in enumerate(docs):
        formatted_docs += f"Document {i+1}:\n{doc.page_content}\n\n"
    print("Formatted documents:", formatted_docs)
    return formatted_docs

prompt_template = """Answer the question based on the context below.: {context}
Question: {question}

Provide a detailed answer. However, if the context does not contain the answer, respond with 'I don't know'.
Answer:"""

def main():
    """This will the be the main orchestrater for this program calling the other functions as needed."""
    print("Starting the knowledge base retrieval agent...")
    vector_store = document_ingestion()
    # commented out for now to avoid multiple ingestions as we already have the vectors in pinecone

    #Here comes the retrieval part
    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 3})
    # this bascially means that for any query, we will retrieve top 3 similar documents/chunks from the vector store
    query = "What is Weaviate? and what are it's features?"
    print("Retrieving documents for the query:", query)
    retrieved_docs = retriever.invoke(query)
    print(f"Retrieved {len(retrieved_docs)} documents.")
    context = format_documents(retrieved_docs)
    print("Context for the LLM:", context)

    # mehod 1: using prompt template and llm directly
    prompt = prompt_template.format(context=context, question=query)
    llm = ChatGoogleGenerativeAI(
        google_api_key=os.environ.get("GOOGLE_API_KEY"),
        model="gemini-flash-latest",
        temperature=0.2,
    )
    response = llm.invoke(
        {
            "messages": [
                HumanMessage(content=prompt)
            ]
        } )
    print("LLM Response:")
    print(response.content)
    





if __name__ == "__main__":
    main()