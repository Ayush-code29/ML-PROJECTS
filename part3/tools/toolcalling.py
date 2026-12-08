from dotenv import load_dotenv
load_dotenv()
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool
from rich import print
#1 creating a tool
@tool
def get_length(text:str)-> int :
    """It returns the number of characters in a given text"""
    return len(text)

llm = ChatGoogleGenerativeAI(model='gemini-3.5-flash-lite')
#2 tool binding
llm_with_tool = llm.bind_tools([get_length])
result = llm.invoke("Hello")
result2 = llm_with_tool.invoke("Hello")
print(result)
print()
print()
print()
print()
print()
print(result2)
# when to use those tools
# LLM find out which tool is to be used
