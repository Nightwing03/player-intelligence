# APIS Learning Plan — Continuity Document

## Project
Autonomous Player Intelligence System (APIS)
GitHub: github.com/Nightwing03/player-intelligence
Stack: LangChain 0.3.25, LangGraph, Ollama (qwen2.5), Groq, Gemini, ChromaDB, PRAW

## Current day
Day 8 — Tools and function calling

## Completed days
- Day 1: LangChain fundamentals — chat models, prompt templates, output parsers
- Day 2: LCEL — pipe operator, streaming, batch, RunnableParallel
- Day 3: Memory — RunnableWithMessageHistory, session management, trim_messages
- Day 4: Document loaders, text splitters, embeddings, ChromaDB
- Day 5: Retrievers, RAG chains, contextual compression
- Day 6: Conversational RAG, history-aware retriever, query reformulation
- Day 7: Consolidation, GitHub setup, git history cleanup

## Completed APIS components
- src/utils/llm.py — model-agnostic get_llm() factory
- src/chains/sentiment_prototype.py — batch signal extraction prototype
- src/ingestion/patch_notes_ingester.py — patch notes ingestion pipeline
- src/ingestion/patch_rag_chain.py — patch notes RAG query chain
- src/chains/conversational_patch_chain.py — conversational interface for dashboard

## Remaining plan
- Day 8: Tools and function calling
- Day 9: LangGraph agents
- Days 10-14: Build APIS end to end

## Key decisions made
- LangChain pinned to 0.3.25 / langchain-core 0.3.59
- Primary LLM: Ollama qwen2.5 (local, Apple Silicon)
- Fallbacks: Groq llama-3.3-70b, Gemini 2.0 Flash
- Embeddings: all-MiniLM-L6-v2 (local, free)
- Vector store: ChromaDB persistent at data/chroma_db
- Game: Marvel Rivals (subreddit: r/marvelrivals)
- No paid APIs — all free data sources

## Learning style
- Quiz before code every day
- 15-minute rule before asking for help
- Function-per-block format for all builds
- Verbal explanation at end of each day

## If starting a new chat
Paste this document and say:
"Continue my AI developer learning plan from Day [X].
Here is my continuity document: [paste]"