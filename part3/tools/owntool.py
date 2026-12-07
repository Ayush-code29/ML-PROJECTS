from langchain.tools import tool
@tool
def get_greeting(name:str)->str:
    """Generate a greeting message for a user"""
    return f"Hello {name}, Welcome to the AI World"

result = get_greeting.invoke({"name":"Ayush"})
print(result)