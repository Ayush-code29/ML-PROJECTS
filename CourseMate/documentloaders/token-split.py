from langchain_text_splitters import TokenTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Load notes.txt from same directory
file_path = BASE_DIR / "machine_learning.pdf"
docloader = PyPDFLoader(str(file_path))
docs = docloader.load()
splitter = TokenTextSplitter(chunk_size = 20,chunk_overlap = 3)
chunks = splitter.split_documents(docs)
print(chunks[0].page_content)
