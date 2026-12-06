
import streamlit as st
import time
import hashlib
import tempfile
from pathlib import Path

from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI
)

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate


# =========================================================
# 1. CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="PDF Intelligence | AI Research Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "chroma-db"

DB_PATH.mkdir(exist_ok=True)

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
BATCH_SIZE = 10

# =========================================================
# 2. CUSTOM CSS
# =========================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #0b0f0e;
    color: #e5e7eb;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

/* Sidebar */

section[data-testid="stSidebar"] {
    background: #101715;
    border-right: 1px solid #24302b;
}

section[data-testid="stSidebar"] .block-container {
    padding-top: 2rem;
}

/* Main hero */

.hero {
    padding: 32px;
    border-radius: 20px;
    background: linear-gradient(
        135deg,
        #14251e,
        #101715 65%,
        #14221c
    );
    border: 1px solid #294236;
    margin-bottom: 25px;
}

.hero-tag {
    color: #6ee7a8;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.hero-title {
    font-size: 38px;
    font-weight: 800;
    color: #f8fafc;
    margin-top: 12px;
    margin-bottom: 10px;
}

.hero-desc {
    color: #9ca3af;
    font-size: 15px;
    line-height: 1.7;
}

/* Section headings */

.section-title {
    color: #f3f4f6;
    font-size: 20px;
    font-weight: 700;
    margin-top: 25px;
    margin-bottom: 15px;
}

/* Metric cards */

.metric-card {
    background: #131c18;
    border: 1px solid #263a30;
    border-radius: 14px;
    padding: 18px;
    min-height: 105px;
}

.metric-label {
    color: #9ca3af;
    font-size: 12px;
    margin-bottom: 8px;
}

.metric-value {
    color: #6ee7a8;
    font-size: 25px;
    font-weight: 800;
}

/* Upload box */

div[data-testid="stFileUploader"] {
    background: #121a16;
    border: 1px dashed #426650;
    border-radius: 14px;
    padding: 15px;
}

/* Buttons */

.stButton > button {
    background: #168451;
    color: white;
    border: none;
    border-radius: 10px;
    min-height: 43px;
    font-weight: 700;
    transition: 0.2s ease;
}

.stButton > button:hover {
    background: #1b9d61;
    color: white;
    border: none;
}

/* Chat input */

.stChatInput textarea {
    background: #17211b;
    border: 1px solid #345443;
    border-radius: 12px;
    color: white;
}

/* Chat messages */

div[data-testid="stChatMessage"] {
    background: #121a16;
    border: 1px solid #263a30;
    border-radius: 14px;
    padding: 15px;
    margin-bottom: 12px;
}

/* Expander */

div[data-testid="stExpander"] {
    background: #121a16;
    border: 1px solid #263a30;
    border-radius: 12px;
}

/* Status */

.status-text {
    color: #6ee7a8;
    font-size: 13px;
    font-weight: 600;
}

.footer {
    text-align: center;
    color: #64748b;
    font-size: 12px;
    margin-top: 50px;
    padding: 20px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. SESSION STATE
# =========================================================

if "retriever" not in st.session_state:
    st.session_state.retriever = None

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = None

if "pdf_hash" not in st.session_state:
    st.session_state.pdf_hash = None

if "total_chunks" not in st.session_state:
    st.session_state.total_chunks = 0

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "processed" not in st.session_state:
    st.session_state.processed = False


# =========================================================
# 4. INITIALIZE MODELS
# =========================================================

@st.cache_resource
def get_embedding_model():

    return GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001"
    )


@st.cache_resource
def get_llm():

    return ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite"
    )


# =========================================================
# 5. PDF PROCESSING FUNCTION
# =========================================================

def process_pdf(uploaded_file):

    file_bytes = uploaded_file.getvalue()

    pdf_hash = hashlib.sha256(file_bytes).hexdigest()

    # Unique collection for each PDF
    collection_name = f"pdf_{pdf_hash[:20]}"

    # Save uploaded PDF temporarily
    temp_path = None

    try:

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf"
        ) as temp_file:

            temp_file.write(file_bytes)
            temp_path = Path(temp_file.name)

        # Load PDF
        loader = PyPDFLoader(str(temp_path))
        docs = loader.load()

        if not docs:
            raise ValueError("No readable pages found in this PDF.")

        # Split documents
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP
        )

        chunks = splitter.split_documents(docs)

        if not chunks:
            raise ValueError("No text could be extracted from this PDF.")

    finally:

        if temp_path and temp_path.exists():
            temp_path.unlink()

    # Embedding model
    embedding_model = get_embedding_model()

    # Initialize ChromaDB
    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=embedding_model,
        persist_directory="chroma-db"
    )

    existing_count = vectorstore._collection.count()

    # Reuse a completed collection if available.
    # Rebuild incomplete collections to avoid missing chunks.
    if existing_count != len(chunks):

        if existing_count > 0:
            vectorstore.delete_collection()

        vectorstore = Chroma(
            collection_name=collection_name,
            embedding_function=embedding_model,
            persist_directory="chroma-db"
        )

        # Batch embedding
        progress_bar = st.progress(0)

        status = st.empty()

        batch_size = BATCH_SIZE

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

            completed = i + len(batch)

            progress = completed / len(chunks)

            progress_bar.progress(progress)

            status.write(
                f"Embedding documents: {completed}/{len(chunks)}"
            )

            time.sleep(2)

        progress_bar.empty()
        status.empty()

    # Create retriever
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 4,
            "fetch_k": 10,
            "lambda_mult": 0.5
        }
    )

    return {
        "vectorstore": vectorstore,
        "retriever": retriever,
        "pdf_hash": pdf_hash,
        "total_chunks": len(chunks),
        "total_pages": len(docs)
    }


# =========================================================
# 6. RAG PROMPT
# =========================================================

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a helpful AI document assistant.

Your job is to answer questions using the provided document context.

Rules:
1. Use ONLY the provided context.
2. Do not make up facts or information.
3. Give clear, accurate and well-structured answers.
4. Explain concepts in simple language whenever possible.
5. If the answer is not present in the context,
   say exactly:
   "I could not find the answer in the document."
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


# =========================================================
# 7. ASK QUESTION FUNCTION
# =========================================================

def ask_question(query):

    retriever = st.session_state.retriever

    # Retrieve relevant documents
    docs = retriever.invoke(query)

    # Prepare context
    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    # Create prompt
    final_prompt = prompt.invoke({
        "context": context,
        "question": query
    })

    # Generate response
    llm = get_llm()

    response = llm.invoke(final_prompt)

    # As requested: using response.text
    answer = response.text

    return answer, docs


# =========================================================
# 8. SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("""
    <div style="padding-bottom:20px;">

        <div style="
            font-size:25px;
            font-weight:800;
            color:#f8fafc;
        ">
            📚 DocuMind
        </div>

        <div style="
            font-size:12px;
            color:#8b9b91;
            margin-top:5px;
        ">
            AI-powered PDF Intelligence
        </div>

    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("### Upload your document")

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        help="Upload a PDF to start asking questions."
    )

    if uploaded_file:

        st.success(f"Selected: {uploaded_file.name}")

        if st.button(
            "Process PDF",
            use_container_width=True
        ):

            try:

                with st.spinner(
                    "Reading PDF and building your knowledge base..."
                ):

                    result = process_pdf(uploaded_file)

                    st.session_state.vectorstore = result["vectorstore"]

                    st.session_state.retriever = result["retriever"]

                    st.session_state.pdf_hash = result["pdf_hash"]

                    st.session_state.pdf_name = uploaded_file.name

                    st.session_state.total_chunks = result["total_chunks"]

                    st.session_state.processed = True

                    st.session_state.chat_history = []

                st.success("PDF processed successfully!")

                st.rerun()

            except Exception as e:

                st.error(f"Processing failed: {str(e)}")

    st.markdown("---")

    st.markdown("### Document status")

    if st.session_state.processed:

        st.markdown(
            f"""
            <div style="
                background:#14251c;
                border:1px solid #2c5940;
                border-radius:12px;
                padding:15px;
            ">

                <div style="color:#6ee7a8;font-weight:700;">
                    ● Document Ready
                </div>

                <div style="
                    color:#d1d5db;
                    font-size:13px;
                    margin-top:10px;
                    word-break:break-word;
                ">
                    {st.session_state.pdf_name}
                </div>

                <div style="
                    color:#9ca3af;
                    font-size:12px;
                    margin-top:8px;
                ">
                    {st.session_state.total_chunks} chunks indexed
                </div>

            </div>
            """,
            unsafe_allow_html=True
        )

    else:

        st.info("No document processed yet.")

    st.markdown("---")

    if st.button(
        "Clear Chat History",
        use_container_width=True
    ):

        st.session_state.chat_history = []
        st.rerun()

    if st.button(
        "Reset Current Document",
        use_container_width=True
    ):

        st.session_state.retriever = None
        st.session_state.vectorstore = None
        st.session_state.pdf_name = None
        st.session_state.pdf_hash = None
        st.session_state.total_chunks = 0
        st.session_state.processed = False
        st.session_state.chat_history = []

        st.rerun()

    st.markdown("---")

    st.markdown("""
    <div style="
        color:#64748b;
        font-size:12px;
        line-height:1.8;
    ">
        <b style="color:#a7b5ac;">Powered by</b><br>
        Gemini Embeddings<br>
        ChromaDB<br>
        LangChain<br>
        Gemini LLM
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# 9. MAIN HERO SECTION
# =========================================================

st.markdown("""
<div class="hero">

    <div class="hero-tag">
        YOUR PERSONAL AI RESEARCH ASSISTANT
    </div>

    <div class="hero-title">
        Chat with your documents.
    </div>

    <div class="hero-desc">
        Upload any PDF, understand complex topics, extract information
        and get accurate answers directly from your documents.
        Powered by Retrieval Augmented Generation.
    </div>

</div>
""", unsafe_allow_html=True)


# =========================================================
# 10. METRICS
# =========================================================

col1, col2, col3 = st.columns(3)

with col1:

    st.markdown(
        f"""
        <div class="metric-card">

            <div class="metric-label">
                DOCUMENT STATUS
            </div>

            <div class="metric-value">
                {"Ready" if st.session_state.processed else "Waiting"}
            </div>

        </div>
        """,
        unsafe_allow_html=True
    )

with col2:

    st.markdown(
        f"""
        <div class="metric-card">

            <div class="metric-label">
                TOTAL CHUNKS
            </div>

            <div class="metric-value">
                {st.session_state.total_chunks}
            </div>

        </div>
        """,
        unsafe_allow_html=True
    )

with col3:

    st.markdown(
        f"""
        <div class="metric-card">

            <div class="metric-label">
                RETRIEVAL METHOD
            </div>

            <div class="metric-value" style="font-size:20px;">
                MMR Search
            </div>

        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# 11. CHAT SECTION
# =========================================================

st.markdown(
    '<div class="section-title">💬 Ask your document</div>',
    unsafe_allow_html=True
)

if not st.session_state.processed:

    st.markdown("""
    <div style="
        background:#121a16;
        border:1px solid #263a30;
        border-radius:16px;
        padding:35px;
        text-align:center;
        margin-top:15px;
    ">

        <div style="font-size:45px;">📄</div>

        <div style="
            font-size:21px;
            color:#f8fafc;
            font-weight:700;
            margin-top:12px;
        ">
            Your document workspace is empty
        </div>

        <div style="
            font-size:14px;
            color:#9ca3af;
            margin-top:10px;
        ">
            Upload a PDF from the sidebar and process it
            to start your conversation.
        </div>

    </div>
    """, unsafe_allow_html=True)

else:

    st.markdown(
        f"""
        <div style="
            color:#9ca3af;
            font-size:13px;
            margin-bottom:15px;
        ">
            Currently chatting with:
            <b style="color:#6ee7a8;">
                {st.session_state.pdf_name}
            </b>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Suggested questions
    with st.expander("Try some example questions"):

        examples = [
            "What is this document about?",
            "Explain the important concepts.",
            "Summarize the entire document.",
            "What are the key takeaways?"
        ]

        for example in examples:

            if st.button(
                example,
                key=f"example_{example}",
                use_container_width=True
            ):

                st.session_state.pending_query = example
                st.rerun()

    # Display previous conversation
    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message["role"] == "assistant" and message.get("sources"):

                with st.expander("View retrieved document chunks"):

                    for i, doc in enumerate(message["sources"]):

                        st.markdown(f"**Chunk {i + 1}**")

                        st.write(doc.page_content)

                        st.caption(
                            f"Page: {doc.metadata.get('page', 'N/A') + 1}"
                            if isinstance(doc.metadata.get("page"), int)
                            else f"Page: {doc.metadata.get('page', 'N/A')}"
                        )

    # Handle suggested question
    pending_query = st.session_state.pop(
        "pending_query",
        None
    )

    query = st.chat_input(
        "Ask anything about your PDF..."
    )

    if pending_query:
        query = pending_query

    if query:

        # Display user question
        with st.chat_message("user"):

            st.markdown(query)

        st.session_state.chat_history.append({
            "role": "user",
            "content": query
        })

        # Generate answer
        with st.chat_message("assistant"):

            with st.spinner("Searching your document and generating answer..."):

                try:

                    answer, retrieved_docs = ask_question(query)

                    st.markdown(answer)

                    with st.expander("View retrieved document chunks"):

                        for i, doc in enumerate(retrieved_docs):

                            st.markdown(f"**Chunk {i + 1}**")

                            st.write(doc.page_content)

                            page = doc.metadata.get("page")

                            if isinstance(page, int):
                                page += 1

                            st.caption(
                                f"Page: {page if page is not None else 'N/A'}"
                            )

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": retrieved_docs
                    })

                except Exception as e:

                    error_message = f"Something went wrong: {str(e)}"

                    st.error(error_message)

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": error_message
                    })


# =========================================================
# 12. FOOTER
# =========================================================

st.markdown("""
<div class="footer">

    Built with Streamlit, LangChain, ChromaDB and Google Gemini.

    <br>

    Your documents. Your knowledge. One intelligent assistant.

</div>
""", unsafe_allow_html=True)
