
import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Movie Information Extractor",
    page_icon="🎬",
    layout="centered"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
    .stApp {
        background: #0f1117;
    }

    .main-title {
        text-align: center;
        font-size: 2.5rem;
        font-weight: 800;
        color: #ffffff;
        margin-bottom: 5px;
    }

    .subtitle {
        text-align: center;
        color: #a1a1aa;
        font-size: 1rem;
        margin-bottom: 30px;
    }

    .section-title {
        font-size: 1.15rem;
        font-weight: 700;
        color: #e5e7eb;
        margin-bottom: 10px;
    }

    .stTextArea textarea {
        background-color: #1c1f2a;
        color: white;
        border: 1px solid #343746;
        border-radius: 12px;
    }

    .stTextArea textarea:focus {
        border-color: #a78bfa;
        box-shadow: 0 0 0 1px #a78bfa;
    }

    div.stButton > button {
        width: 100%;
        height: 48px;
        border-radius: 10px;
        background: linear-gradient(90deg, #7c3aed, #a855f7);
        color: white;
        font-size: 16px;
        font-weight: 700;
        border: none;
    }

    div.stButton > button:hover {
        border: 1px solid #c4b5fd;
        color: white;
        background: linear-gradient(90deg, #6d28d9, #9333ea);
    }

    .output-heading {
        color: #c4b5fd;
        font-size: 1.5rem;
        font-weight: 750;
        margin-bottom: 15px;
    }

    .footer {
        text-align: center;
        color: #71717a;
        font-size: 0.8rem;
        margin-top: 40px;
    }
</style>
""", unsafe_allow_html=True)


# ---------------- MODEL ----------------

@st.cache_resource
def get_model():
    return ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite"
    )


model = get_model()


# ---------------- CHAT PROMPT TEMPLATE ----------------

prompt = ChatPromptTemplate.from_messages([

    (
        "system",
        """
        You are an expert movie information extraction assistant.

        Your task is to analyze a paragraph about a movie and
        extract all useful information in a structured format.

        Follow these rules strictly:

        1. Extract information only from the provided paragraph.
        2. Never invent or assume missing information.
        3. If information is missing, write "Not mentioned".
        4. Extract multiple values wherever applicable.
        5. Distinguish actors from the characters they portray.
        6. Do not confuse directors, writers and producers.
        7. Keep the summary short, meaningful and easy to understand.
        8. Preserve names and dates accurately.
        9. If the movie title is not identifiable, write "Not identified".
        """
    ),

    (
        "human",
        """
        Analyze the following movie paragraph and extract useful information.

        MOVIE PARAGRAPH:
        {movie_paragraph}

        Return your response in the following format:

        MOVIE INFORMATION:

        1. Movie Name:
        2. Release Year:
        3. Genre:
        4. Language:
        5. Country:
        6. Director:
        7. Writers:
        8. Producers:
        9. Production Companies:
        10. Music Composer:
        11. Cinematography:

        12. CAST:
            - Actor Name:
              Character Name:

        13. Plot / Storyline:
        14. Main Themes:
        15. Important Keywords:
        16. Notable Facts:

        QUICK SUMMARY:
        Write a concise summary of the paragraph in 3-5 sentences.

        KEY TAKEAWAYS:
        - Mention 3-5 important points.

        MISSING INFORMATION:
        - Mention important details that were not provided.

        Return only the structured extraction.
        """
    )

])


# ---------------- UI HEADER ----------------

st.markdown(
    '<div class="main-title">🎬 Movie Information Extractor</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Extract structured movie details using Google Gemini AI</div>',
    unsafe_allow_html=True
)

st.divider()


# ---------------- USER INPUT ----------------

st.markdown(
    '<div class="section-title">📝 Enter Movie Paragraph</div>',
    unsafe_allow_html=True
)

para = st.text_area(
    label="Movie paragraph",
    placeholder="Example: Interstellar is a 2014 science fiction film directed by Christopher Nolan...",
    height=220,
    label_visibility="collapsed"
)

st.write("")

extract_button = st.button(
    "✨ Extract Movie Information",
    use_container_width=True
)


# ---------------- EXTRACTION ----------------

if extract_button:

    if not para.strip():
        st.warning("Please enter a movie paragraph first.")

    else:
        try:
            with st.spinner("Analyzing movie details with Gemini AI..."):

                final_prompt = prompt.invoke({
                    "movie_paragraph": para
                })

                response = model.invoke(final_prompt)

            st.divider()

            st.markdown(
                '<div class="output-heading">📋 Extracted Movie Information</div>',
                unsafe_allow_html=True
            )

            st.markdown(response.text)

            st.success("Movie information extracted successfully!")

        except Exception as e:
            st.error(f"Something went wrong: {str(e)}")


# ---------------- FOOTER ----------------

st.markdown("""
<div class="footer">
    Powered by Google Gemini & LangChain
</div>
""", unsafe_allow_html=True)
