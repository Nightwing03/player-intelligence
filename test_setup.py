from src.utils.llm import get_llm

def test_provider(provider):
    print(f"\nTesting {provider}...")
    try:
        llm = get_llm(provider)
        response = llm.invoke("Reply with three exact words: setup is working")
        print(f"#{provider}: {response.content}")
    except Exception as e:
        print(f"#{provider} failed with error: {e}")

if __name__ == "__main__":
    test_provider("ollama")
    test_provider("groq")
    test_provider("gemini")