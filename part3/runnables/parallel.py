from dotenv import load_dotenv
load_dotenv()
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel
from langchain_core.runnables import RunnableLambda
short_prompt = ChatPromptTemplate.from_template("Explain {topic} in simple words in one to two lines")
detailed_prompt = ChatPromptTemplate.from_template("Explain {topic} in simple words in four to five lines")
model = ChatGoogleGenerativeAI(model='gemini-3.5-flash-lite')

parser = StrOutputParser()
chain = RunnableParallel({
    "short": RunnableLambda(lambda x : x['short']) | short_prompt | model | parser,
    "detailed": RunnableLambda(lambda x : x['detailed']) | detailed_prompt | model | parser
})
result = chain.invoke({
    "short":{"topic":"Machine learning"},
    "detailed":{"topic":"Deep learning"}
})
print(result['short'])
print(result['detailed'])