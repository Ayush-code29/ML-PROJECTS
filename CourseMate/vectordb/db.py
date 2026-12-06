from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
from langchain_core.documents import Document

load_dotenv()

# Step 1: Create documents
docs = [
    Document(
        page_content="Python is widely used in Artificial Intelligence.",
        metadata={"source": "AI_book"}
    ),
    Document(
        page_content="Pandas is used for data analysis in Python.",
        metadata={"source": "DataScience_book"}
    ),
    Document(
        page_content="Neural networks are used in deep learning.",
        metadata={"source": "DL_book"}
    ),
]

# Step 2: Create embedding model
embedding_model = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)

# Step 3: Create vector database
vectorstore = Chroma.from_documents(
    documents=docs,
    embedding=embedding_model,
    persist_directory="chroma-db",
    collection_name="my_collection"
)

# # Step 4: Perform semantic search
# result = vectorstore.similarity_search(
#     "What is used for data analysis?",
#     k=2
# )

# # Step 5: Print results
# for doc in result:
#     print("Content:", doc.page_content)
#     print("Metadata:", doc.metadata)
#     print("-------------------")