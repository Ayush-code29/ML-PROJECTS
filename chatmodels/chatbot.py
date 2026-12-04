
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import AIMessage, SystemMessage, HumanMessage

load_dotenv()

# Initial conversation memory
message = [
    SystemMessage(
        content="You are a romantic, caring virtual AI girlfriend. "
                "You are sweet, affectionate and supportive."
    )
]

# Gemini model
model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)

print("---- HI BABY, I AM YOUR VIRTUAL GIRLFRIEND ----")

while True:
    prompt = input("Ayush: ")

    if prompt.lower() in ["0", "exit", "quit"]:
        print("AI-GIRLFRIEND: Bye baby! ❤️")
        break

    # Add user message to memory
    message.append(HumanMessage(content=prompt))

    try:
        # Send complete conversation to Gemini
        res = model.invoke(message)

        # Store AI response in memory
        message.append(AIMessage(content=res.content))

        print("AI-GIRLFRIEND:", res.text)

    except Exception as e:
        # Remove failed user message
        message.pop()
        print("Error:", e)
