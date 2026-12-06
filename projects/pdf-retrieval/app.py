
from dotenv import load_dotenv
from pathlib import Path

from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

# 1. Embedding model
embedding_model = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)

# 2. Load existing ChromaDB
DB_PATH = BASE_DIR / "chroma-db"

vectorstore = Chroma(
    collection_name="deep_learning_test_v1",
    persist_directory="chroma-db",
    embedding_function=embedding_model
)

print("Total stored documents:",
      vectorstore._collection.count())

# 3. Create retriever
retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 4,
        "fetch_k": 10,
        "lambda_mult": 0.5
    }
)

# 4. Initialize LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)

# 5. Prompt template
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a helpful AI assistant.

Use ONLY the provided context to answer the question.

If the answer is not present in the context,
say: "I could not find the answer in the document."
"""
        ),
        (
            "human",
            """Context:
{context}

Question:
{question}
"""
        )
    ]
)

print("RAG system created successfully!")
print("Press 0 to exit")

# 6. Question-answer loop
while True:

    query = input("\nYou: ")

    if query == "0":
        break

    # Retrieve relevant documents
    docs = retriever.invoke(query)

    print("\nRetrieved documents:", len(docs))

    # Debugging: inspect retrieved chunks
    for i, doc in enumerate(docs):
        print(f"\n--- Retrieved Chunk {i+1} ---")
        print(doc.page_content[:300])

    # Create context
    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    # Generate prompt
    final_prompt = prompt.invoke({
        "context": context,
        "question": query
    })

    # Generate answer
    response = llm.invoke(final_prompt)

    print(f"\nAI: {response.text}")
