"""
APIS Component: Patch Notes RAG Query Chain
Answers questions about specific patch changes using ChromaDB retrieval.
Used by the Patch Correlation Agent to understand what changed per patch.
"""
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from src.utils.llm import get_llm
from dotenv import load_dotenv

load_dotenv()

CHROMA_PATH = "data/chroma_db"

def get_patch_rag_chain(patch_version: str = None):
    """
    Returns a RAG chain for querying patch notes.
    
    Args:
        patch_version: Optional filter to query a specific patch only.
                      If None, searches across all patches.
    
    Returns:
        A retrieval chain ready to answer patch note questions.
    """
    embeddings = HuggingFaceEmbeddings(model_name = "all-MiniLM-L6-v2")
    vector_store = Chroma(
        collection_name = "patch_notes",
        embedding_function = embeddings,
        persist_directory = CHROMA_PATH
    )
    
    # Filter by patch version if specified
    search_kwargs = {"k": 4, "fetch_k": 10}
    if patch_version:
        search_kwargs["filter"] = {"patch_version": patch_version}
    
    retriever = vector_store.as_retriever(
        search_type = "mmr",
        search_kwargs = search_kwargs
    )
    
    llm = get_llm('ollama')

    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are an expert analyst for Marvel Rivals patch notes.
        Answer questions using ONLY the provided patch note context.
        Be specific — mention exact numbers, percentages, and mechanic names.
        If the answer is not in the context, say exactly: 'Not found in patch notes.'
        
        Context: {context}"""),
        ("human", "{input}")
    ])

    stuff_chain = create_stuff_documents_chain(llm, prompt)
    return create_retrieval_chain(retriever, stuff_chain)

def query_patch_changes(hero: str, patch_version: str = None) -> dict:
    """
    Query what changed for a specific hero in a patch.
    
    Args:
        hero: Hero name e.g. "Iron Fist"
        patch_version: Patch version e.g. "1.3"
    
    Returns:
        dict with keys: answer, sources, patch_version
    """
    chain = get_patch_rag_chain(patch_version)

    query = f"What specific changes were made to {hero} in this patch? Include all numbers and percentages"
    
    result = chain.invoke({"input": query})
    return {
        "hero": hero,
        "patch_version": patch_version or "All",
        "answer": result["answer"],
        "sources": [
            {
                "content": doc.page_content[:200],
                "patch": doc.metadata.get("patch_version", "unknown")
            }
            for doc in result["context"]
        ]
    }

if __name__ == "__main__":
    #Test the patch correlation query chain
    heroes = ["Iron Fist", "Luna Snow", "Storm"]

    for hero in heroes:
        print(f"\n{'='*50}")
        result = query_patch_changes(hero = hero, patch_version = '1.3')
        print(f"Hero: {result['hero']}")
        print(f"Patch Version: {result['patch_version']}")
        print(f"Changes: {result['answer']}")
        print(f"Sources used: {len(result['sources'])}")
