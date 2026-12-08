from dotenv import load_dotenv
load_dotenv()
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool
from rich import print
from langchain_core.messages import HumanMessage,SystemMessage,AIMessage
#1 creating a tool
@tool
def get_length(text:str)-> int :
    """It returns the number of characters in a given text"""
    return len(text)

llm = ChatGoogleGenerativeAI(model='gemini-3.5-flash-lite')
#2 tool binding
llm_with_tool = llm.bind_tools([get_length])
# result = llm.invoke("Hello")
# result2 = llm_with_tool.invoke("Hello")

# when to use those tools
# LLM find out which tool is to be used
# result = llm.invoke("return the no. of characters in given string : 'hello how are you'")
# result = llm_with_tool.invoke("return the no. of characters in given string : 'hello how are you'")

# if result.tool_calls:
#     tool_call = result.tool_calls[0];
# tool_name = tool_call["name"]
# tool_args = tool_call['args']
# tool_result = get_length.invoke(tool_call['args'])
# final_response = llm_with_tool.invoke("the length of text is {tool_result}")
# print(final_response.text)
tools = {
    "get_length":get_length,
}
message = []
query = HumanMessage("Return the number of characters in given text: 'Hello how are you' ") 
message.append(query)
result = llm_with_tool.invoke(message)
message.append(result)
if result.tool_calls:
    tool_name = result.tool_calls[0]["name"]
    tool_message = tools[tool_name].invoke(result.tool_calls[0])
    message.append(tool_message)
# print(message)
result = llm_with_tool.invoke(message)
print(result.text)