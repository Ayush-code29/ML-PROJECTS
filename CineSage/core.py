from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage,AIMessage,HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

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
para = input("Give your paragraph: ")
final_prompt = prompt.invoke({"movie_paragraph":para})

response = model.invoke(final_prompt)
print(response.text)

# specific task ke liye chat prompt templates use karna
