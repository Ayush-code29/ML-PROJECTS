
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import AIMessage, SystemMessage, HumanMessage

load_dotenv()
print("choose your ai mode")
print("press 1 for Angry mode ")
print("press 2 for funny mode ")
choice = int(input("Tell your response"))
if choice==1:
    mode = "You are a very angry ai agent"
elif choice==2:
    mode = "You are a very funny ai agent"
else:
    mode = "You are a romantic, caring virtual AI girlfriend. You are sweet, affectionate and supportive."
# Initial conversation memory
message = [
    SystemMessage(
        content= mode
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
