from langchain_core.documents import Document
#from src.utils.llm import get_llm
from dotenv import load_dotenv

load_dotenv()

#Block 1 — Document object anatomy

def document_anatomy():
    """
    Understand what a Document object is before loading real files.
    """
    doc = Document(
        page_content="Iron Fist damage increased by 15%. Luna Snow ultimate duration reduced by 2 seconds.",
        metadata={
            "source": "patch_1.3_notes",
            "game": "Marvel Rivals",
            "patch_version": "1.3",
            "date": "2025-01-15"
        }
    )
    print(f"Content: {doc.page_content}")
    print(f"Metadata: {doc.metadata}")
    print(f"Type: {type(doc)}")
    print(f"Content Length: {len(doc.page_content)} characters")

#document_anatomy()

#Block 2 - Loader

from langchain_community.document_loaders import TextLoader

def load_patch_notes():
    """
    Load patch notes from a text file into Document objects.
    """
    loader = TextLoader(
        "data/patch_notes/rivals_patch_1_3.txt",
        encoding = "utf-8"
    )
    docs = loader.load()
    print(f"Number of documents loaded: {len(docs)}")
    print(f"Content preview: {docs[0].page_content[:200]}...")
    print(f"Metadata: {docs[0].metadata}")

    return docs

docs = load_patch_notes()

#Block 3 — Text splitting

from langchain_text_splitters import RecursiveCharacterTextSplitter

def split_documents(docs):
    """
    Split patch notes into chunks for embedding.
    Understand how chunk_size and chunk_overlap affect the result.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size = 500,
        chunk_overlap = 50,
        length_function = len,
        add_start_index = True  # adds char position to metadata
    )
    chunks = splitter.split_documents(docs)

    print(f"Original documents: {len(docs)}")
    print(f"Chunks after splitting: {len(chunks)}")
    print(f"\nChunk1 content: {chunks[0].page_content}")
    print(f"\nChunk 1 metadata: {chunks[0].metadata}")
    print(f"\nChunk 2 content:\n{chunks[1].page_content}")
    print(f"\nChunk 2 metadata: {chunks[1].metadata}")

    print(f"\nLast 50 chars of chunk 1: ...{chunks[0].page_content[-50:]}")
    print(f"First 50 chars of chunk 2: {chunks[1].page_content[:50]}...")

    return chunks

chunks = split_documents(docs)

#Block 4 — Embeddings

from langchain_huggingface import HuggingFaceEmbeddings

def embeddings(chunks):
    """
    Convert text chunks into vectors using a free local embedding model.
    sentence-transformers runs on Apple Silicon with Metal acceleration.
    """
    embeddings = HuggingFaceEmbeddings(
        model_name = "all-MiniLM-L6-v2"
    )
    query = "Iron fist damage changes"
    query_vector = embeddings.embed_query(query)
    print(f"Query: {query}")
    print(f"Query Vector dimensions: {len(query_vector)}")
    print(f"Query vector (first 5 values): {query_vector[:5]}")
    print(f"Type: {type(query_vector)}")
    chunk_vector = embeddings.embed_documents([chunks[0].page_content])
    print(f"\n Chunk vector dimensions: {len(chunk_vector[0])}")

    return embeddings

embeddings = embeddings(chunks)

#Block 5 — Store in ChromaDB and query

from langchain_chroma import Chroma

def chroma_store(chunks, embeddings):
    """
    Store chunks in ChromaDB and run similarity search.
    This is the core of the patch notes retrieval system in APIS.
    """
    vector_store = Chroma.from_documents(
        documents = chunks,
        embedding = embeddings,
        collection_name = "patch_notes",
        persist_directory = "data/chroma_db"
    )
    print(f"Stored {len(chunks)} chunks in ChromaDB")
    print(f"Persisted directory: data/chroma_db")

    # Similarity search — the core of retrieval
    queries = [
        "Iron Fist damage changes",
        "healing reductions",
        "bug fixes for maps",
        "ranked matchmaking changes"
    ]
    for query in queries:
        print(f"\nQuery: {query}")
        results = vector_store.similarity_search(query, k = 2)
        for i, result in enumerate(results):
            print(f"Result {i+1}: {result.page_content[:100]}...")
    return vector_store

vector_store = chroma_store(chunks, embeddings)