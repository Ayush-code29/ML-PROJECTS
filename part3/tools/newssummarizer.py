from dotenv import load_dotenv
load_dotenv()
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.prompts import ChatMessagePromptTemplate,ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
search_tool = TavilySearchResults(max_result = 5)
llm = ChatGoogleGenerativeAI(model='gemini-3.5-flash-lite')
prompt = ChatPromptTemplate.from_template("You are a helpful assistant summarize the following news into following bullet points {news}")
chain = prompt | llm | StrOutputParser()
result = search_tool.run("Latest AI news of 2026")
ans = chain.invoke({"news":result})
print(ans)