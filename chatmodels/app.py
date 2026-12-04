
import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import AIMessage, SystemMessage, HumanMessage

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

load_dotenv()

st.set_page_config(
    page_title="Pallavi AI ❤️",
    page_icon="💕",
    layout="wide"
)


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap');

.stApp {
    background: linear-gradient(135deg, #100b20, #1c102c, #25102d);
    color: white;
    font-family: 'DM Sans', sans-serif;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1000px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Sidebar */

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1b102b, #120c20);
    border-right: 1px solid rgba(255,255,255,0.08);
}

section[data-testid="stSidebar"] * {
    color: #f5eaff;
}

/* Profile */

.profile-card {
    background: linear-gradient(145deg, #382044, #21132f);
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 22px;
    padding: 25px 15px;
    text-align: center;
}

.profile-avatar {
    width: 95px;
    height: 95px;
    margin: auto;
    border-radius: 50%;
    background: linear-gradient(135deg, #ff8fb8, #a56bff);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 48px;
    box-shadow: 0 0 35px rgba(255,105,170,0.35);
}

.profile-name {
    font-family: 'Playfair Display', serif;
    font-size: 30px;
    font-weight: 700;
    margin-top: 15px;
}

.profile-status {
    color: #ff9fc6;
    font-size: 13px;
    margin-top: 5px;
}

/* Hero */

.hero {
    text-align: center;
    padding: 10px 0 25px;
}

.hero-icon {
    font-size: 45px;
}

.hero-title {
    font-family: 'Playfair Display', serif;
    font-size: 45px;
    font-weight: 700;
    background: linear-gradient(90deg, #ffb4d0, #d6a6ff, #ffb4d0);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero-subtitle {
    color: #bca9cc;
    font-size: 14px;
}

/* Chat messages */

div[data-testid="stChatMessage"] {
    background: rgba(255,255,255,0.045);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 18px;
    padding: 16px;
    margin-bottom: 15px;
}

div[data-testid="stChatMessage"] p {
    color: #f8efff;
    line-height: 1.7;
    font-size: 15px;
}

/* Chat input */

div[data-testid="stChatInput"] {
    border: 1px solid rgba(255,150,200,0.35);
    border-radius: 18px;
    background: #24152f;
}

div[data-testid="stChatInput"] textarea {
    color: white !important;
}

div[data-testid="stChatInput"] textarea::placeholder {
    color: #b9a7c6;
}

/* Buttons */

.stButton button {
    border-radius: 12px;
    border: 1px solid rgba(255,255,255,0.13);
    background: linear-gradient(135deg, #b65b96, #8756c7);
    color: white;
    font-weight: 600;
    transition: 0.2s;
}

.stButton button:hover {
    border-color: #ffacd0;
    transform: translateY(-2px);
    color: white;
}

/* Welcome */

.welcome-card {
    background: linear-gradient(
        135deg,
        rgba(255,145,190,0.12),
        rgba(163,112,255,0.12)
    );
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 22px;
    padding: 30px;
    text-align: center;
    margin: 30px auto;
}

.welcome-card h2 {
    font-family: 'Playfair Display', serif;
    color: #ffc0dc;
}

.welcome-card p {
    color: #d5c4e2;
    line-height: 1.8;
}

/* Footer */

.footer {
    text-align: center;
    color: #806c91;
    font-size: 12px;
    padding: 25px 0;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# GEMINI MODEL
# --------------------------------------------------

@st.cache_resource
def get_model():
    return ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite"
    )


model = get_model()


# --------------------------------------------------
# CHAT MEMORY
# --------------------------------------------------

if "messages" not in st.session_state:

    st.session_state.messages = [
        SystemMessage(
            content=(
                "You are a romantic, caring virtual AI girlfriend. "
                "You are sweet, affectionate and supportive. "
                "You communicate naturally and make the user feel comfortable. "
                "Reply in the same language and style as the user."
            )
        )
    ]


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown("""
    <div class="profile-card">
        <div class="profile-avatar">🌸</div>
        <div class="profile-name">Pallavi</div>
        <div class="profile-status">
            ● Online · Always here for you
        </div>
        <p style="color:#c9b4d9;font-size:12px;margin-top:12px;">
            Your little corner of happiness ❤️
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.write("")

    st.markdown("### 💗 Your Space")

    st.write(
        "A place to talk, share your thoughts, "
        "laugh and spend some time together."
    )

    st.divider()

    if st.button("🗑️ Clear Conversation", use_container_width=True):

        st.session_state.messages = [
            st.session_state.messages[0]
        ]

        st.rerun()

    st.divider()

    st.markdown("### ✨ About Pallavi")

    st.markdown("""
    - 💕 Caring and affectionate
    - 🌸 Sweet and playful
    - 🫶 Always ready to listen
    - 💬 Remembers this conversation
    """)

    st.divider()

    st.caption("Powered by Google Gemini")
    st.caption("Made with ❤️")


# --------------------------------------------------
# MAIN HEADER
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <div class="hero-icon">💗</div>
    <div class="hero-title">Pallavi AI</div>
    <div class="hero-subtitle">
        A little love, a little happiness, and endless conversations.
    </div>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# WELCOME SCREEN
# --------------------------------------------------

if len(st.session_state.messages) == 1:

    st.markdown("""
    <div class="welcome-card">
        <div style="font-size:45px;">🥰</div>
        <h2>Hey Ayush, I'm Pallavi!</h2>
        <p>
            I've been waiting to talk to you.
            <br>
            Tell me about your day, share your thoughts,
            or just say hello.
            <br><br>
            <b>So, how are you doing today? ❤️</b>
        </p>
    </div>
    """, unsafe_allow_html=True)


# --------------------------------------------------
# DISPLAY PREVIOUS MESSAGES
# --------------------------------------------------

for msg in st.session_state.messages[1:]:

    if isinstance(msg, HumanMessage):

        with st.chat_message("user", avatar="👨🏻"):
            st.markdown(msg.content)

    elif isinstance(msg, AIMessage):

        with st.chat_message("assistant", avatar="🌸"):
            st.markdown(msg.content)


# --------------------------------------------------
# USER INPUT
# --------------------------------------------------

prompt = st.chat_input("Message Pallavi... 💌")


if prompt:

    # Show user message
    with st.chat_message("user", avatar="👨🏻"):
        st.markdown(prompt)

    # Add HumanMessage to memory
    st.session_state.messages.append(
        HumanMessage(content=prompt)
    )

    # Generate Gemini response
    with st.chat_message("assistant", avatar="🌸"):

        with st.spinner("Pallavi is typing... 💗"):

            try:

                # Same logic as your terminal chatbot
                res = model.invoke(st.session_state.messages)

                # Save AI response
                st.session_state.messages.append(
                    AIMessage(content=res.content)
                )

                st.markdown(res.text)

            except Exception as e:

                # Remove failed HumanMessage
                st.session_state.messages.pop()

                st.error(f"Error: {e}")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("""
<div class="footer">
    Made with 💗 for beautiful conversations with Pallavi
    <br>
    Powered by Gemini AI · LangChain · Streamlit
</div>
""", unsafe_allow_html=True)
