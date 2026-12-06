
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import time

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

# 1. Load PDF
file_path = BASE_DIR / "deep_learning.pdf"

loader = PyPDFLoader(str(file_path))
docs = loader.load()

print("Total pages:", len(docs))

# 2. Split documents
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150
)

chunks = splitter.split_documents(docs)

print("Total chunks:", len(chunks))

# 3. Embedding model
embedding_model = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)

# 4. Initialize ChromaDB
vectorstore = Chroma(
    collection_name="deep_learning_test_v1",
    embedding_function=embedding_model,
    persist_directory="chroma-db"
)

# 5. Embed documents in batches
batch_size = 20

for i in range(0, len(chunks), batch_size):

    batch = chunks[i:i + batch_size]

    ids = [
        f"dl_chunk_{j}"
        for j in range(i, i + len(batch))
    ]

    vectorstore.add_documents(
        documents=batch,
        ids=ids
    )

    print(f"Embedded {i + len(batch)}/{len(chunks)} chunks")

    time.sleep(2)

print("\nVector database created successfully!")

print("Total stored documents:",
      vectorstore._collection.count())
