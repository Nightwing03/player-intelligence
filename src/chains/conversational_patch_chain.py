"""
APIS Component: Conversational Patch Analysis Chain
Powers the optional Streamlit dashboard where studio developers
can interactively interrogate patch note analysis.
NOT used in the automated pipeline — only for human-facing interface.
"""

from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain
from langchain_classic.chains import create_history_aware_retriever
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from src.utils.llm import get_llm
from dotenv import load_dotenv

load_dotenv()
CHROMA_PATH = "data/chroma_db"

def build_conversational_patch_chain(
    provider: str = "ollama",
    session_id: str = "default"
):
    """
    Builds a conversational RAG chain for patch note analysis.
    
    Args:
        provider: LLM provider — "ollama", "groq", or "gemini"
        session_id: Unique session identifier for history isolation
    
    Returns:
        Tuple of (chain_with_history, config)
    """
    llm = get_llm(provider)
    embeddings = HuggingFaceEmbeddings(model_name = "all-MiniLM-L6-v2")
    vector_store = Chroma(
        collection_name = "patch_notes",
        embedding_function = embeddings,
        persist_directory = CHROMA_PATH
    )
    base_retriever = vector_store.as_retriever(
        search_type = 'mmr',
        search_kwargs = {"k": 3, "fetch_k": 10}
    )

    reformulation_prompt = ChatPromptTemplate.from_messages([
        ("system", """Given chat history and the latest question,
        reformulate into a standalone question with full context.
        Use full hero names instead of pronouns.
        Return only the reformulated question, nothing else."""),
        MessagesPlaceholder(variable_name = "history"),
        ("human", "{input}")
    ])

    history_aware_retriever = create_history_aware_retriever(llm, base_retriever, reformulation_prompt)

    answer_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a Marvel Rivals patch analyst for a game studio.
        Answer using ONLY the provided context.
        Be specific — cite exact numbers, percentages, and mechanic names.
        Structure your answer clearly for a developer audience.
        If not in context: 'Not found in patch notes.'
        
        Context: {context}"""),
        MessagesPlaceholder(variable_name = "history"),
        ("human", "{input}")
    ])

    answer_chain = create_stuff_documents_chain(llm, answer_prompt)
    conversational_rag = create_retrieval_chain(history_aware_retriever, answer_chain)
    
    store = {}

    def get_session_history(session_id: str) -> InMemoryChatMessageHistory():
        if session_id not in store:
            store[session_id] = InMemoryChatMessageHistory()
        return store[session_id]
    
    chain_with_history = RunnableWithMessageHistory(
        conversational_rag,
        get_session_history,
        input_messages_key = "input",
        output_messages_key = "answer",
        history_messages_key = "history"
    )

    config = {"configurable": {"session_id": session_id}}

    return chain_with_history, config

def chat_with_patch_notes(
    question: str,
    chain,
    config: dict
) -> str:
    """
    Send a question to the conversational patch chain.
    
    Args:
        question: User's question about patch notes
        chain: The conversational RAG chain
        config: Session config with session_id
    
    Returns:
        Answer string
    """
    result = chain.invoke({"input": question}, config = config)
    return(result["answer"])

if __name__ == "__main__":
    print("Building conversational patch chain...")
    chain, config = build_conversational_patch_chain(
        provider = "ollama",
        session_id = "studio_dev_001"
    )

    #Simulate a game studio developer interrogating the patch
    conversation = [
        "Give me a summary of all hero balance changes in patch 1.3",
        "Which of those changes are most likely to affect the competitive meta?",
        "What does the developer note say about Iron Fist specifically?",
        "Based on the patch notes, what would you recommend monitoring in community feedback?"
    ]
    print("\n=== Studio Developer Patch Analysis Session ===\n")
    for question in conversation:
        print(f"Developer: {question}")
        answer = chat_with_patch_notes(question, chain, config)
        print(f"APIS: {answer}\n")
        print("-" * 50)