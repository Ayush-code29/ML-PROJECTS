
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.document_loaders import TextLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
load_dotenv()

# Initialize Gemini
model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)
splitter = RecursiveCharacterTextSplitter(chunk_size=100,chunk_overlap=10)
# Create prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an AI that summarizes the text."),
    ("human", "{data}")
])

# Get current Python file directory
BASE_DIR = Path(__file__).resolve().parent

# Load notes.txt from same directory
file_path = BASE_DIR / "machine_learning.pdf"

loader = PyPDFLoader(str(file_path), encoding="utf-8")

documents = loader.load()
chunks = splitter.split_documents(documents)
# Format prompt
final_prompt = prompt.format_messages(
    data=chunks
)

# Generate response
result = model.invoke(final_prompt)


print(result.text)


