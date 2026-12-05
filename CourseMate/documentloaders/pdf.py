from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

# Initialize Gemini
model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)
BASE_DIR = Path(__file__).resolve().parent

# Load notes.txt from same directory
file_path = BASE_DIR / "machine_learning.pdf"
docloader = PyPDFLoader(str(file_path))
docs = docloader.load()
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an AI that summarizes the text."),
    ("human", "{data}")
])
final_prompt = prompt.format_messages(data = docs)
result = model.invoke(final_prompt)
print(result.text)