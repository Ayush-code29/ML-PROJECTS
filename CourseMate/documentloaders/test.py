from langchain_community.document_loaders import TextLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
load_dotenv()
model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)
prompt = ChatPromptTemplate.from_messages([("system","""you are AI that summarizes the text"""),("Human","""{data}""")])
loader = TextLoader(
    "notes.txt"
)
documents = loader.load()
final_prompt = prompt.format_messages({"data":documents[0].page_content})
result = model.invoke(final_prompt)
print(result.text)


