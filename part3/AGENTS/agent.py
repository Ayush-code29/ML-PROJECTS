from dotenv import load_dotenv
load_dotenv()
import os
import requests
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.messages import HumanMessage,SystemMessage,AIMessage,ToolMessage
from tavily import TavilyClient
llm = ChatGoogleGenerativeAI(model='gemini-3.5-flash-lite')
