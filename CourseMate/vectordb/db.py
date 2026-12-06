from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
from langchain_core.documents import Document
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
load_dotenv()

# Step 1: Create documents
BASE_DIR = Path(__file__).resolve().parent

# Load notes.txt from same directory
file_path = BASE_DIR / "deep_learning.pdf"
docloader = PyPDFLoader(str(file_path))
docs = docloader.load()
splitter = RecursiveCharacterTextSplitter(chunk_size=100,chunk_overlap=10)
chunks = splitter.split_documents(docs)

# Step 2: Create embedding model
embedding_model = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)

# Step 3: Create vector database
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory="chroma-db",
    collection_name="my_collection"
)

