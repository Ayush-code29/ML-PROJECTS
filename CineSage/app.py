
import streamlit as st
from dotenv import load_dotenv
from typing import List, Optional
from pydantic import BaseModel, Field

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

load_dotenv()

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Movie Extractor AI",
    page_icon="🎬",
    layout="centered"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
    .stApp {
        background-color: #0f1117;
        color: #ffffff;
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
        margin-bottom: 30px;
    }

    .section-heading {
        font-size: 1.2rem;
        font-weight: 700;
        color: #c4b5fd;
        margin-bottom: 12px;
    }

    .movie-title {
        font-size: 1.7rem;
        font-weight: 800;
        color: #ffffff;
        margin-bottom: 12px;
    }

    div.stButton > button {
        width: 100%;
        height: 48px;
        border-radius: 10px;
        background: linear-gradient(90deg, #7c3aed, #a855f7);
        color: white;
        font-weight: 700;
        border: none;
    }

    div.stButton > button:hover {
        color: white;
        border: 1px solid #c4b5fd;
    }

    .footer {
        text-align: center;
        color: #71717a;
        font-size: 0.8rem;
        margin-top: 35px;
    }
</style>
""", unsafe_allow_html=True)


# ---------------- PYDANTIC MODEL ----------------

class Movie(BaseModel):
    title: str
    release_year: Optional[int] = None
    genre: List[str] = Field(default_factory=list)
    director: Optional[str] = None
    cast: List[str] = Field(default_factory=list)
    rating: Optional[float] = None
    summary: str


# ---------------- MODEL ----------------

@st.cache_resource
def get_model():
    return ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite"
    )


model = get_model()


# ---------------- OUTPUT PARSER ----------------

parser = PydanticOutputParser(
    pydantic_object=Movie
)


# ---------------- PROMPT TEMPLATE ----------------

prompt = ChatPromptTemplate.from_messages([

    (
        "system",
        """
        You are an expert movie information extraction assistant.

        Extract movie information only from the given paragraph.

        Follow these rules:

        1. Never invent information.
        2. Use null for missing optional information.
        3. Use an empty list for missing genre or cast.
        4. Rating must be a number if available.
        5. Keep the summary concise and meaningful.
        6. Follow the required output format strictly.

        {format_instructions}
        """
    ),

    (
        "human",
        """
        Extract movie information from this paragraph:

        {paragraph}
        """
    )

])


# ---------------- HEADER ----------------

st.markdown(
    '<div class="main-title">🎬 Movie Extractor AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Transform movie descriptions into structured information using Gemini AI</div>',
    unsafe_allow_html=True
)

st.divider()


# ---------------- INPUT SECTION ----------------

st.markdown(
    '<div class="section-heading">📝 Enter Movie Paragraph</div>',
    unsafe_allow_html=True
)

paragraph = st.text_area(
    "Movie paragraph",
    placeholder="Example: Interstellar is a 2014 science fiction film directed by Christopher Nolan...",
    height=220,
    label_visibility="collapsed"
)

st.write("")

extract = st.button(
    "✨ Extract Movie Information"
)


# ---------------- EXTRACTION ----------------

if extract:

    if not paragraph.strip():

        st.warning("Please enter a movie paragraph first.")

    else:

        try:

            with st.spinner("Gemini is extracting movie information..."):

                # Format the prompt
                final_prompt = prompt.invoke({
                    "paragraph": paragraph,
                    "format_instructions": parser.get_format_instructions()
                })

                # Invoke Gemini
                response = model.invoke(final_prompt)

                # IMPORTANT: Use response.text instead of response.content
                # response.text gives the textual response for the parser
                movie = parser.parse(response.text)

            st.success("Movie information extracted successfully!")

            st.divider()

            # ---------------- MOVIE TITLE ----------------

            st.markdown(
                f'<div class="movie-title">🎬 {movie.title}</div>',
                unsafe_allow_html=True
            )

            # ---------------- BASIC DETAILS ----------------

            col1, col2 = st.columns(2)

            with col1:

                st.markdown("**Release Year**")
                st.write(
                    movie.release_year
                    if movie.release_year is not None
                    else "Not mentioned"
                )

                st.markdown("**Director**")
                st.write(movie.director or "Not mentioned")

            with col2:

                st.markdown("**Rating**")
                st.write(
                    movie.rating
                    if movie.rating is not None
                    else "Not mentioned"
                )

                st.markdown("**Genres**")

                st.write(
                    ", ".join(movie.genre)
                    if movie.genre
                    else "Not mentioned"
                )

            st.divider()

            # ---------------- CAST ----------------

            st.markdown("### 🎭 Cast")

            if movie.cast:

                for actor in movie.cast:
                    st.markdown(f"- {actor}")

            else:

                st.write("Not mentioned")

            st.divider()

            # ---------------- SUMMARY ----------------

            st.markdown("### 📖 Movie Summary")

            st.write(movie.summary)


        except Exception as e:

            st.error(f"Extraction failed: {str(e)}")


# ---------------- FOOTER ----------------

st.markdown("""
<div class="footer">
    Powered by Google Gemini | LangChain | Pydantic
</div>
""", unsafe_allow_html=True)
