# internal imports
import os
from dotenv import load_dotenv
# external imports

# file imports

def main():
    print("Hello from langchain-course!")
    load_dotenv()
    print("Environment variables loaded.")
    print("test variable:", os.environ.get("OPENAI_API_KEY"))

if __name__ == "__main__":
    main()
