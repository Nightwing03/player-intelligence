from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()

CHROMA_PATH = "data/chroma_db"

def get_vector_store():
    embeddings = HuggingFaceEmbeddings(model_name = "all-MiniLM-L6-v2")
    return Chroma(
        collection_name = "patch_notes",
        embedding_function = embeddings,
        persist_directory = CHROMA_PATH
    )

#Block 1 — Retriever basics

def retriever_basics():
    """
    Convert vector store to retriever and understand the difference.
    """
    vector_store = get_vector_store()
    # Basic similarity retriever
    similarity_retriever = vector_store.as_retriever(
        search_type = "similarity",
        search_kwargs = {"k": 3}
    )
    # MMR retriever — diverse results
    mmr_retriever = vector_store.as_retriever(
        search_type = "mmr",
        search_kwargs = {"k": 3, "fetch_k": 10}
    )

    query = "Iron Fist changes"

    print("--- Similarity Results ---")
    sim_results = similarity_retriever.invoke(query)
    for i, doc in enumerate(sim_results):
        print(f"[{i+1}] {doc.page_content[:120]}...")
    mmr_results = mmr_retriever.invoke(query)
    for i, doc in enumerate(mmr_results):
        print(f"[{i+1}] {doc.page_content[:120]}...")

    print(f"\nSimilarity returned {len(sim_results)} docs")
    print(f"MMR returned {len(mmr_results)} docs")

    return mmr_retriever

retriever = retriever_basics()

#Block 2 — Basic RAG chain with create_stuff_documents_chain

from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain
from langchain_core.prompts import ChatPromptTemplate
from src.utils.llm import get_llm

def basic_rag(retriever):
    """
    Full RAG chain — retriever + stuff documents + LLM.
    This is the foundation of the patch correlation query system.
    """
    llm = get_llm('ollama')
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are an expert analyst for Marvel Rivals patch notes.
        Answer questions using ONLY the provided patch note context.
        If the answer is not in the context, say 'Not found in patch notes.'
        Always mention which specific change you are referencing.
        
        Context: {context}"""),
        ("human", "{input}")
    ])

    # Stuff chain — concatenates all retrieved chunks into {context}
    stuff_chain = create_stuff_documents_chain(llm, prompt)

    # Retrieval chain — connects retriever + stuff chain
    rag_chain = create_retrieval_chain(retriever, stuff_chain)

    queries = [
        "What changes were made to Iron Fist?",
        "Were there any healing reductions in this patch?",
        "What bug fixes were included?",
        "How did the ranked system change?"
    ]

    for query in queries:
        print(f"\nQuery: {query}")
        result = rag_chain.invoke({"input": query})
        print(f"A: {result['answer']}")
        print(f"Sources: {len(result['context'])} chunks used")
        for chunk in result['context']:
            print(f"     - patch {chunk.metadata.get('patch_version', 'unknown')}: {chunk.page_content[:60]}...")

    return rag_chain

rag_chain = basic_rag(retriever)

#Block 3 — Contextual compression

from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import LLMChainExtractor

def contextual_retriever():
    """
    Contextual compression — strips irrelevant content from retrieved chunks.
    Critical for APIS when a chunk contains multiple heroes but query is about one.
    """
    llm = get_llm('ollama')
    vector_store = get_vector_store()

    base_retriever = vector_store.as_retriever(
        search_type = "similarity",
        search_kwargs = {"k": 3}
    )

    compressor = LLMChainExtractor.from_llm(llm)
    compressor_retriever = ContextualCompressionRetriever(
        base_compressor = compressor,
        base_retriever = base_retriever
    )

    query = "What specifically changed for Luna Snow"

    print(" --- Without Compression --- ")
    base_results = base_retriever.invoke(query)
    for doc in base_results:
        print(f"Chunk ({len(doc.page_content)} chars): {doc.page_content[:200]}...")
    
    print(" --- With Compression ---")
    results = compressor_retriever.invoke(query)
    for doc in results:
        print(f"Chunk ({len(doc.page_content)} chars): {doc.page_content[:200]}...")
    
contextual_retriever()