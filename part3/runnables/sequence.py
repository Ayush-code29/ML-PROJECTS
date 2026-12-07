from dotenv import load_dotenv
load_dotenv()
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
prompt = ChatPromptTemplate.from_template("Explain {topic} in simple words in two to three lines")
model = ChatGoogleGenerativeAI(model='gemini-3.5-flash-lite')
parser = StrOutputParser()
chain = prompt | model | parser
result = chain.invoke("Machine learning")
print(result)

print(True and False)