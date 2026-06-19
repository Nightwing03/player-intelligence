from langchain_ollama import ChatOllama
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

def get_llm(provider: str = "ollama", model: str = None):
    """
    Model agostic LLM wrapper
    Swap any model at any time by changing provider and model
    Providers: Ollama, Groq, Gemini
    """
    if provider == "ollama":
        return ChatOllama(
            model = model or "qwen2.5",
            temperature = 0.1
        )
    elif provider == "groq":
        return ChatGroq(
            model = model or "llama-3.3-70b-versatile",
            temperature = 0.1
        )
    elif provider == "gemini":
        return ChatGoogleGenerativeAI(
            model = model or "gemini-2.5-flash",
            temperature = 0.1
        )
    else:
        raise ValueError(f"Invalid provider: {provider}, must be one of: ollama, groq, gemini!")
