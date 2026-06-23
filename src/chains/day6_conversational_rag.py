from langchain.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_chroma import Chroma
from src.utils.llm import get_llm
from dotenv import load_dotenv

load_dotenv()

CHROMA_PATH = "data/chroma_db"
llm = get_llm('ollama')

def get_vector_store():
    embeddings = HuggingFaceEmbeddings(model_name = "all-MiniLM-L6-v2")
    return Chroma(
        collection_name = "patch_notes",
        embedding_function = embeddings,
        persist_directory = CHROMA_PATH
    )

#Block 1 — See the failure first

def demo_failure():
    """
    Shows why basic RAG fails at follow-up questions.
    """
    vector_store = get_vector_store()
    search_kwargs = {"k": 4}
    retriever = vector_store.as_retriever(
        search_type = "mmr",
        search_kwargs = search_kwargs
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", """Answer using only the patch note context provided.
        Context: {context}"""),
        ("human", "{input}")
    ])

    rag_chain = create_retrieval_chain(retriever, create_stuff_documents_chain(llm, prompt))

    # Turn 1 — works fine
    r1 = rag_chain.invoke({"input": "What changes were made to Storm?"})
    print(f"Turn 1: {r1['answer']}\n")

    # Turn 2 — fails because "she" has no meaning to the retriever
    r2 = rag_chain.invoke({"input": "Is she considered overpowered now?"})
    print(f"Turn 2 (should fail): {r2['answer']}")
    print("\nNotice: Turn 2 doesn't know who 'she' refers to")

#demo_failure()

#Block 2 — History-aware retriever

from langchain_classic.chains import create_history_aware_retriever
from langchain_core.prompts import MessagesPlaceholder

def history_aware_retriever():
    """
    History-aware retriever reformulates vague follow-up questions
    into standalone queries before retrieval.
    """
    vector_store = get_vector_store()
    base_retriever = vector_store.as_retriever(
        search_kwargs = {"k": 3}
    )
    reformulation_prompt = ChatPromptTemplate.from_messages([
        ("system", """Given a chat history and the latest user question,
        reformulate the question to be fully standalone — no pronouns,
        no references to previous messages. If already standalone, return as-is.
        Do NOT answer the question, just reformulate it.
        If referring to a hero mentioned earlier, use their full name."""),
        MessagesPlaceholder(variable_name = "history"),
        ("human", "{input}")
    ])

    # History-aware retriever — reformulates then retrieves
    history_aware_retriever = create_history_aware_retriever(
        llm,
        base_retriever,
        reformulation_prompt
    )

    return history_aware_retriever


#Block 3 — Full conversational RAG chain

from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

def conversational_rag():
    """
    Complete conversational RAG chain combining:
    - History-aware retriever (reformulates queries)
    - Stuff documents chain (answers with context)
    - RunnableWithMessageHistory (manages session history)
    """
    history_awr_retriever = history_aware_retriever()

    # Answer prompt — includes both history and retrieved context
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
    # Full conversational RAG chain
    conversational_rag = create_retrieval_chain(history_awr_retriever, answer_chain)

    store = {}

    def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
        if session_id not in store:
            store[session_id] = InMemoryChatMessageHistory()
        return store[session_id]

    #Wrap with Message History
    chain_with_history = RunnableWithMessageHistory(
        conversational_rag,
        get_session_history,
        input_messages_key = "input",
        history_messages_key = "history",
        output_messages_key = "answer"
    )

    config = {"configurable": {"session_id": "patch_analysis_001"}}
    
    # Multi-turn conversation about patch notes
    questions = [
        "What changes were made to Storm in this patch?",
        "Is she considered overpowered now based on those changes?",
        "What about the other heroes — were any nerfed?",
        "Which of the changes you mentioned do you think will impact ranked play most?"
    ]

    print("=== Conversational Patch Analysis ===\n")
    for i, question in enumerate(questions, 1):
        result = chain_with_history.invoke(
            {"input": question},
            config=config
        )
        print(f"Turn {i}: {question}")
        print(f"Answer: {result['answer']}")
        print(f"Chunks used: {len(result['context'])}\n")

    # Show history was maintained
    history = store["patch_analysis_001"].messages
    print(f"Total messages in history: {len(history)}")

    return chain_with_history

conversational_rag()