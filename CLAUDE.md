# Player Intelligence System — Project Context

## What this project is
An autonomous multi-agent AI system that monitors gaming 
community signals across Reddit, Steam, and YouTube, 
detects what players want, tracks sentiment shifts after 
each game patch, and delivers a structured weekly 
intelligence brief to game studio developers.

## Target game for demo
Marvel Rivals (subreddit: r/marvelrivals)

## Tech stack
- LangChain LCEL for extraction chains
- LangGraph for multi-agent orchestration  
- Ollama (qwen2.5) as primary LLM — local, free, no limits
- Groq (llama-3.3-70b) as fallback — fast cloud inference
- Gemini (gemini-2.0-flash) as second fallback
- ChromaDB for vector storage
- SQLite for raw data persistence
- PRAW for Reddit API
- APScheduler for automated pipeline runs

## Model usage pattern
All LLM calls go through src/utils/llm.py get_llm() factory.
Never instantiate a model directly — always use get_llm().

## Current status
Day 10 — APIS build day 1: ingestion pipeline + signal extraction agent

## Key design principles
- Model agnostic: swap any LLM with one line
- Every component is independently testable
- No paid APIs — all free data sources
- Pipeline runs fully automated, no human in loop

## Completed APIS components
- src/utils/llm.py
- src/chains/sentiment_prototype.py
- src/ingestion/patch_notes_ingester.py (patch notes ingestion pipeline)
- src/ingestion/patch_rag_chain.py (patch notes RAG query chain)
- src/chains/conversational_patch_chain.py (patch notes dev monitoring)
- src/chains/day8_tools.py (APIS tool prototypes)
- src/agents/day9_langgraph.py (APIS agent prototype)
