# Step 1: Setup API Keys for Groq, OpenAI and Tavily
import os
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY")
GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY")

# Step 2: Setup LLM & Tools
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch

groq_llm = ChatGroq(model = "llama-3.3-70b-versatile")
google_llm = ChatGoogleGenerativeAI(model = "gemini-3.5-flash")

search_tool = TavilySearch(max_results=2)

# Step 3: Setup AI Agent with Search tool functionality
from langchain.agents import create_agent
from langchain_core.messages import AIMessage

system_prompt = """Act as an AI Chatbot who is smart and friendly"""

def get_response_from_ai_agent(llm_id, query, allow_search, system_prompt, provider):
    if provider == "Groq":
        llm = ChatGroq(model = llm_id)
    elif provider == "GoogleGenerativeAI":
        llm = ChatGoogleGenerativeAI(model = llm_id, google_api_key=GOOGLE_API_KEY)

    tools = [TavilySearch(max_results=2)] if allow_search else []
    agent = create_agent (
        model = llm,
        tools = tools,
        system_prompt = system_prompt
    )   

    # query = "Tell me about the trend in crypto markets"
    state = {"messages" : query}
    response = agent.invoke(state)
    messages = response["messages"]

    for message in reversed(messages):
        if isinstance(message, AIMessage):
            content = message.content

            # OpenAI/Groq usually return a string
            if isinstance(content, str):
                return content

            # Gemini often returns a list of content blocks
            elif isinstance(content, list):
                text = ""
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "text":
                        text += item.get("text", "")
                return text

    return "No response received."
