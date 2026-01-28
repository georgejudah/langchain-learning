# internal imports
import os

from dotenv import load_dotenv
# for converting the response into pydantic structured output
from pydantic import BaseModel, Field

# external imports
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
# groq imports
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
import json

def main() -> None:
    print("Hello from langchain-course!")
    load_dotenv()
    print("Environment variables loaded.")

    google_api_key = os.environ.get("GOOGLE_API_KEY")
    if not google_api_key:
        print("GOOGLE_API_KEY is not set; skipping Gemini call.")
        return

    gemini_model = os.environ.get("GEMINI_MODEL", "gemini-flash-latest")

    information = "David Beckam"
    summary_template = """
given the information {information} about a person I want you to create:
1. A short summary.
2. Two interesting facts about them.
"""

    prompt = PromptTemplate(input_variables=["information"], template=summary_template)
    # llm = ChatGoogleGenerativeAI(
    #     google_api_key=google_api_key,
    #     model=gemini_model,
    #     temperature=0.2,
    # )
    llm = ChatGroq(
    model_name="llama-3.3-70b-versatile",
    temperature=0.7
)
    
    # information about temperature and other parameters can be found here:
        # **Temperature Settings** 🌡️

        # Low (0.0): Predictable, consistent responses

        # Medium (0.3): Balance of consistency and creativity

        # High (1.0): Very creative, unpredictable responses

    chain = prompt | llm
    try:
        response = chain.invoke(input={"information": information})
        print("LLM response:")
        print(response.content)
    except Exception as e:
        print("Gemini call failed:", e)
        msg = str(e)
        if "smith.langchain.com" in msg and ("403" in msg or "Forbidden" in msg):
            print(
                "LangSmith tracing is enabled, but the LangSmith API is rejecting ingestion (403 Forbidden). "
                "Common causes:\n"
                "- Wrong endpoint for your account region (try LANGCHAIN_ENDPOINT=https://eu.api.smith.langchain.com if you use EU data region)\n"
                "- API key is for a different LangSmith org/workspace, revoked, or lacks write permissions\n"
                "- You set LANGCHAIN_API_KEY to a non-LangSmith key by mistake\n"
                "Fix: verify LANGSMITH_API_KEY is a real LangSmith key for the same region as LANGCHAIN_ENDPOINT, or remove LANGCHAIN_ENDPOINT to use the default."
            )
        print(
            "Tip: set GEMINI_MODEL to a model your key supports (e.g. 'gemini-flash-latest' or 'gemini-pro-latest')."
        )

if __name__ == "__main__":
    main()
