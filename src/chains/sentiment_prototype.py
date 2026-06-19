"""
Prototype of the signal extraction chain for APIS.
This is the foundation of the Signal Extraction Agent.
Day 1 version — takes a single post, returns structured sentiment.
"""

from src.utils.llm import get_llm
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

load_dotenv()

def extract_signal_from_post(post_text: str, game: str = "Marvel Rivals") -> dict:
    """
    Takes a raw community post and extracts a structured signal.
    This will become the core of the Signal Extraction Agent in APIS.
    
    Returns:
        dict with keys: topic, sentiment, request_type, intensity
    """

    llm = get_llm('groq')
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are an expert at analyzing gaming community posts. 
        Extract structured signals from player feedback.
        Always respond in valid JSON only. No explanation, just JSON."""),
        ("human", """Analyze this {game} community post and extract a signal.
        
        Post: {post}
        
        Return JSON with these exact keys:
        - topic: string (what game element is being discussed)
        - sentiment: string (positive/negative/neutral)
        - request_type: string (bug_report/feature_request/balance_complaint/praise/discussion)
        - intensity: integer 1-10 (how strongly does the player feel about this)
        - summary: string (one sentence summary of what the player wants or feels)
        """)
    ])

    chain = prompt | llm | JsonOutputParser()

    return chain.invoke({"game": game, "post": post_text})

if __name__ == "__main__":
    test_posts = [
        "Iron Fist is completely broken right now. His damage output is way too high for how easy he is to play. Needs an immediate nerf.",
        "The new map is absolutely gorgeous. Best thing they've added in months, love the verticality.",
        "Getting the same 3 maps over and over in ranked. Please add map voting or at least fix the rotation algorithm."
    ]

    for post in test_posts:
        print(f"\nPost: {post[:60]}...")
        response = extract_signal_from_post(post)
        print(f"Signal: {response}")