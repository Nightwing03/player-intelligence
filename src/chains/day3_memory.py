from src.utils.llm import get_llm
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

llm = get_llm('ollama')
parser = StrOutputParser()

#Block 1 — See the stateless problem first

def stateless_problem():
    """
    Demonstrates the stateless problem.
    The model has no memory of previous invoke() calls.
    """
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful gaming assistant."),
        ("human", "{input}")
    ])
    chain = prompt | llm | parser
    response1 = chain.invoke({"input": "My favourite game is Marvel Rivals."})
    print(f"Response 1: {response1}")
    response2 = chain.invoke({"input": "What is my favorite game?"})
    print(f"Response 2: {response2}")

#stateless_problem()

#Block 2 — Manual history

from langchain_core.messages import SystemMessage, AIMessage, HumanMessage

def manual_history():
    """
    Manually passing history on every call.
    This is what RunnableWithMessageHistory automates.
    """
    history = []
    def chat(user_input: str) -> str:
        messages = [
            SystemMessage(content = "You are a helpful gaming assistant.")
        ] + history + [
            HumanMessage(content = user_input)
        ]
        response = llm.invoke(messages)
        history.append(HumanMessage(content = user_input))
        history.append(AIMessage(content = response.content))

        return response.content

    r1 = chat("My favourite game is Marvel Rivals")
    print(f"Turn 1: {r1}")
    r2 = chat("What is my favorite game?")
    print(f"Turn 2: {r2}")

#manual_history()

#Block 3 — RunnableWithMessageHistory

from langchain_core.prompts import MessagesPlaceholder
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

def message_history():
    """
    RunnableWithMessageHistory automates the load → invoke → save cycle.
    """
    store = {}
    def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
        if session_id not in store:
            store[session_id] = InMemoryChatMessageHistory()
        return store[session_id]
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful gaming assistant."),
        MessagesPlaceholder(variable_name = "history"),
        ("human", "{input}")
    ])
    chain = prompt | llm | parser
    chain_with_history = RunnableWithMessageHistory(
        chain,
        get_session_history,
        input_messages_key = "input",
        history_messages_key = "history"
    )
    config = {"configurable": {"session_id": "user_001"}}
    r1 = chain_with_history.invoke({"input": "My favourite game is Marvel Rivals"}, config = config)
    print(f"Turn 1: {r1}")
    r2 = chain_with_history.invoke({"input": "What is my favorite game?"}, config = config)
    print(f"Turn 2: {r2}")
    r3 = chain_with_history.invoke({"input": "What are the most complained about characters in that game?"}, config=config)
    print(f"Turn 3: {r3}")
    print(f"\nSession user_001 has {len(store['user_001'].messages)} messages")
    for msg in store['user_001'].messages:
        print(f"  {type(msg).__name__}: {msg.content[:60]}...")

#message_history()

#Block 4 — Multiple sessions

def multiple_sessions():
    """
    Demonstrates session isolation.
    Two users, completely separate conversation histories.
    """
    store = {}
    def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
        if session_id not in store:
            store[session_id] = InMemoryChatMessageHistory()
        return store[session_id]
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful gaming assistant."),
        MessagesPlaceholder(variable_name = "history"),
        ("human", "{input}")
    ])
    chain_with_history = RunnableWithMessageHistory(
        prompt | llm | parser,
        get_session_history,
        input_messages_key = "input",
        history_messages_key = "history"
    )
    #User-1 convo
    chain_with_history.invoke(
        {"input": "I main Hulk in Marvel Rivals"},
        config = {"configurable": {"session_id": "user_001"}}
    )
    #User-2 convo
    chain_with_history.invoke(
        {"input": "I main Storm in Marvel Rivals"},
        config={"configurable": {"session_id": "user_002"}}
    )
    # Ask both what they main — should get different answers
    r1 = chain_with_history.invoke(
        {"input": "Which character do i main in marvel rivals?"},
        config = {"configurable": {"session_id": "user_001"}}
    )
    print(f"User 001: {r1}")
    r2 = chain_with_history.invoke(
        {"input": "Which character do i main in marvel rivals?"},
        config = {"configurable": {"session_id": "user_002"}}
    )
    print(f"User 002: {r2}")

#multiple_sessions()

#Block 5 — trim_messages

from langchain_core.messages import trim_messages
from langchain_core.runnables import RunnablePassthrough

def trim_msgs():
    """
    Demonstrates trimming history when it grows too long.
    Critical for long conversations that exceed the context window.
    """
    store = {}
    def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
        if session_id not in store:
            store[session_id] = InMemoryChatMessageHistory()
        return store[session_id]
    trimmer = trim_messages(
        max_tokens = 500,
        strategy = "last",
        token_counter = llm,
        include_system = True,
        allow_partial = False,
        start_on = "human"
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful gaming assistant."),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}")
    ])
    chain = (
        RunnablePassthrough.assign(
            history = lambda x: trimmer.invoke(x["history"])
        )
        | prompt
        | llm
        | parser
    )
    chain_with_history = RunnableWithMessageHistory(
        chain,
        get_session_history,
        input_messages_key = "input",
        history_messages_key = "history"
    )
    config = {"configurable": {"session_id": "user_001"}}
    topics = [
        "Tell me about Iron Fist in Marvel Rivals",
        "What about Storm?",
        "How is the ranked system?",
        "What maps are in the game?",
        "Is the game balanced?"
    ]
    for topic in topics:
        response = chain_with_history.invoke(
            {"input": topic},
            config=config
        )
        print(f"Q: {topic}")
        print(f"A: {response[:80]}...\n")

trim_msgs()