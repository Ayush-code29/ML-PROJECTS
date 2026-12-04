from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage,AIMessage,HumanMessage
model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
