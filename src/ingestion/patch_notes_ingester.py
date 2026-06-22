"""
APIS Component: Patch Notes Ingestion Pipeline
Loads patch notes, splits into chunks, embeds, and stores in ChromaDB.
Run this once per patch — subsequent pipeline runs query the stored data.
"""

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv
import os

load_dotenv()

CHROMA_PATH = "data/chroma_db"
PATCH_NOTES_DIRECTORY = "data/patch_notes"

def get_embeddings():
    """Returns the embedding model used throughout APIS."""
    return HuggingFaceEmbeddings(model_name = "all-MiniLM-L6-v2")

def load_patch_notes(file_path: str) -> list:
    loader = TextLoader(file_path, encoding = "utf-8")
    return loader.load()

def split_patch_notes(docs: list) -> list:
    """
    Split patch notes into chunks optimized for retrieval.
    chunk_size=500 keeps hero-specific sections mostly intact.
    chunk_overlap=50 ensures balance changes aren't split mid-context.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size = 500,
        chunk_overlap = 50,
        length_function = len,
        add_start_index = True
    )
    return splitter.split_documents(docs)

def ingest_patch_notes(file_path: str, patch_version: str) -> Chroma:
    """
    Full ingestion pipeline for a single patch notes file.
    Loads → splits → embeds → stores in ChromaDB.
    
    Args:
        file_path: Path to the patch notes text file
        patch_version: Version string e.g. "1.3" for metadata
    
    Returns:
        Chroma vector store ready for querying
    """
    print(f"Ingesting Patch {patch_version} from {file_path}...")
    
    #Add patch_version to metadata
    docs = load_patch_notes(file_path)
    for doc in docs:
        doc.metadata["patch_version"] = patch_version
        doc.metadata["game"] = "Marvel Rivals"

    chunks = split_patch_notes(docs)
    print(f"Split into {len(chunks)} chunks.")

    embeddings = get_embeddings()
    vector_store = Chroma.from_documents(
        documents = chunks,
        embedding = embeddings,
        collection_name = "patch_notes",
        persist_directory = CHROMA_PATH
    )

    print(f"Stored in ChromaDB at {CHROMA_PATH}")
    return vector_store

def load_existing_store() -> Chroma:
    """
    Load existing ChromaDB without re-embedding.
    Use this for all subsequent queries after initial ingestion.
    """
    embeddings = get_embeddings()
    return Chroma(
        collection_name = "patch_notes",
        embedding_function = embeddings,
        persist_directory = CHROMA_PATH
    )

def query_patch_notes(query: str, k: int = 3) -> list:
    """
    Query the patch notes store for relevant chunks.
    Used by the Patch Correlation Agent on Day 10.
    """
    store = load_existing_store()
    return store.similarity_search(query, k = k)

if __name__ == "__main__":
    #Run ingestion
    vector_store = ingest_patch_notes(
        file_path = "data/patch_notes/rivals_patch_1_3.txt",
        patch_version = "1.3"
    )

    # Test queries relevant to APIS
    test_queries = [
        "Iron Fist damage and ability changes",
        "healing and support hero changes",
        "bug fixes",
        "ranked system changes"
    ]

    print("\n--- Query Results ---")
    for query in test_queries:
        print(f"\nQuery: '{query}'")
        results = query_patch_notes(query)
        for i, result in enumerate(results):
            print(f"  [{i+1}] {result.page_content[:120]}...")
            print(f"       patch: {result.metadata.get('patch_version')}")