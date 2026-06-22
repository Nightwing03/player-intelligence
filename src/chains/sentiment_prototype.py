"""
NOTE ON MEMORY:
This pipeline is intentionally stateless — each Reddit post is 
analyzed independently. We do NOT use RunnableWithMessageHistory 
here because APIS is an automated batch pipeline, not a conversation.
Memory concepts will only apply if a conversational Streamlit 
interface is added later.
"""

from src.utils.llm import get_llm
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser

load_dotenv()

llm = get_llm('ollama')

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

chain = prompt | llm | StrOutputParser() | JsonOutputParser()


def extract_signal_from_post(post_text: str, game: str = "Marvel Rivals") -> dict:
    """
    Single post extraction — kept for cases where you need one result.
    Returns dict with keys: topic, sentiment, request_type, intensity, summary
    """
    return chain.invoke({"game": game, "post": post_text})


def extract_signals_batch(posts: list[dict]) -> list[dict]:
    """
    Batch extraction — preferred method for processing multiple posts.
    Input: list of dicts with keys: game, post
    Output: list of signal dicts in the same order as input
    """
    return chain.batch(posts)


if __name__ == "__main__":
    test_posts = [
        {"game": "Marvel Rivals", "post": "Iron Fist is completely broken right now."},
        {"game": "Marvel Rivals", "post": "The new map is absolutely gorgeous."},
        {"game": "Marvel Rivals", "post": "Getting the same 3 maps in ranked is so boring."},
        {"game": "Marvel Rivals", "post": "Matchmaking takes forever at high rank."},
        {"game": "Marvel Rivals", "post": "Season 2 balance patch was actually really good."},
    ]

    print("Running batch extraction on 5 posts...\n")
    results = extract_signals_batch(test_posts)

    for post, signal in zip(test_posts, results):
        print(f"Post: {post['post'][:60]}...")
        print(f"Signal: {signal}\n")