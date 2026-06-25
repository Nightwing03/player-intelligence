from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.tools import tool as tool_decorator
from src.utils.llm import get_llm
from dotenv import load_dotenv

load_dotenv()
llm = get_llm("groq")

#Block 1 — State, nodes, edges from scratch
def state_nodes_edges():
    """
    Build a simple graph from scratch.
    Understand state, nodes, edges, and compile() before touching agents.
    """
    class PipelineState(TypedDict):
        game: str
        sentiment: str
        recommendation: str

    def analyze_sentiment(state: PipelineState) -> dict:
        """Node 1 — analyzes sentiment for the game."""
        game = state['game']
        # Simulate sentiment analysis
        sentiments = {
            "Marvel Rivals": "mixed",
            "Valorant": "positive",
            "Apex Legends": "negative"
        }
        sentiment = sentiments.get(game, "unknown")
        print(f" [analyze_sentiment] {game} -> {sentiment}")
        return {"sentiment": sentiment}
    
    def generate_recommendation(state: PipelineState) -> dict:
        """Node 2 - generates recommendation based on sentiment."""
        sentiment = state['sentiment']
        #Simulate generation of recommendations
        recommendations = {
            "positive": "Maintain current direction",
            "mixed": "Address top community complaints",
            "negative": "Major intervention needed"
        }
        rec = recommendations.get(sentiment, "unknown")
        print(f" [generate_recommendation] {sentiment} -> {rec}")
        return {"recommendation": rec}

    graph = StateGraph(PipelineState)

    graph.add_node("analyze", analyze_sentiment)
    graph.add_node("recommend", generate_recommendation)

    graph.add_edge(START, "analyze")
    graph.add_edge("analyze", "recommend")
    graph.add_edge("recommend", END)

    app = graph.compile()
    print(f"Compiled graph type: {type(app)}")

    result = app.invoke({"game": "Marvel Rivals", "sentiment": "", "recommendation": ""})
    print(f"Final Result: {result}")

    return app

#Block 2 — Conditional edges

def cond_edges():
    """
    Add conditional routing — different paths based on state.
    This is how the ReAct agent decides to call tools vs stop.
    """
    class RouterState(TypedDict):
        game: str
        sentiment: str
        action: str
        result: str
    
    def classify_sentiment(state: RouterState) -> dict:
        """Classifies game sentiment — determines routing."""
        sentiments = {
            "Marvel Rivals": "negative",
            "Valorant": "positive"
        }
        sentiment = sentiments.get(state['game'], "unknown")
        print(f" [classify] {state['game']} -> {sentiment}")
        return {"sentiment": sentiment}

    def handle_negative(state: RouterState) -> dict:
        """Handles negative sentiment"""
        print(f" [handle_negative] Escalating {state['game']}")
        return {"result": f"URGENT: {state['game']} needs immediate attention!"}

    def handle_positive(state: RouterState) -> dict:
        """Handles positive sentiment games."""
        print(f" [handle_positive] Monitoring {state['game']}")
        return {"result": f"GOOD: {state['game']} performing well"}

    def route_by_sentiment(state: RouterState) -> str:
        """
        Router function — reads state and returns next node name.
        ONLY reads state and returns a string — no computation here.
        """
        if state["sentiment"] == "negative":
            return "handle_negative"
        return "handle_positive"
    
    graph = StateGraph(RouterState)

    graph.add_node("classify", classify_sentiment)
    graph.add_node("handle_negative", handle_negative)
    graph.add_node("handle_positive", handle_positive)

    graph.add_edge(START, "classify")
    graph.add_conditional_edges(
        "classify",
        route_by_sentiment,
        {
            "handle_negative": "handle_negative",
            "handle_positive": "handle_positive"
        }
    )
    graph.add_edge("handle_negative", END)
    graph.add_edge("handle_positive", END)

    app = graph.compile()

    for game in ["Marvel Rivals", "Valorant"]:
        print(f"\nRouting {game}:")
        result = app.invoke({
            "game": game,
            "sentiment": "",
            "action": "",
            "result": ""
        })
        print(f"Result: {result['result']}")

#Block 3 — MessagesState and the tool-calling loop

def messages_state_tools():
    """
    Build the tool-calling loop manually using MessagesState.
    This is what create_react_agent abstracts — understand it first.
    """
    from langgraph.graph import MessagesState

    @tool_decorator
    def get_game_health_score(game_name: str) -> dict:
        """
        Get the health score for a game based on community signals.
        Use this to assess overall game health.
        
        Args:
            game_name: Name of the game to assess
        """
        scores = {
            "Marvel Rivals": {"score": 6.5, "status": "needs attention"},
            "Valorant": {"score": 8.2, "status": "healthy"},
        }
        return scores.get(game_name, {"score": 0.5, "status": "unknown"})

    @tool_decorator
    def get_top_issues(game_name: str) -> dict:
        """
        Get top community issues for a game.
        Use this when you need to know what players are complaining about.
        
        Args:
            game_name: Name of the game
        """
        issues = {
            "Marvel Rivals": ["balance", "matchmaking", "map rotation"],
            "Valorant": ["ranked system", "anti-cheat"],
        }
        return issues.get(game_name, ["no data"])
    
    tools = [get_game_health_score, get_top_issues]
    model_with_tools = llm.bind_tools(tools)

    def model_node(state: MessagesState) -> dict:
        """Model node — calls LLM with current messages."""
        response = model_with_tools.invoke(state["messages"])
        return {"messages": [response]} # add_messages reducer appends this

    tool_node = ToolNode(tools) #handles tool execution automatically

    graph = StateGraph(MessagesState)
    graph.add_node("model", model_node)
    graph.add_node("tools", tool_node)
    graph.add_edge(START, "model")
    graph.add_conditional_edges(
        "model",
        tools_condition, # checks for tool_calls → routes to tools or END
        {"tools": "tools", END: END}
    )
    graph.add_edge("tools", "model") # always loop back after tool execution

    app = graph.compile()

    print("Running tool-calling agent manually built: ")
    result = app.invoke({
        "messages": [HumanMessage(
            content = "What is the health score for Marvel Rivals and what are its top issues?"
        )]
    })

    print(f" Final Answer: {result['messages'][-1].content}")
    print(f" Total messages in state: {len(result['messages'])}")

    for msg in result['messages']:
        print(f" {type(msg).__name__}: {str(msg.content)[:60]}...")

#Block 4 — create_react_agent (the shortcut)

def crt_react_agent():
    """
    Same agent as Block 3 but using create_react_agent.
    Compare the amount of code — this is what the abstraction buys you.
    """
    from langgraph.prebuilt import create_react_agent
    @tool_decorator
    def get_game_health_score(game_name: str) -> dict:
        """
        Get the health score for a game based on community signals.
        Use this to assess overall game health.
        
        Args:
            game_name: Name of the game to assess
        """
        scores = {
            "Marvel Rivals": {"score": 6.5, "status": "needs attention"},
            "Valorant": {"score": 8.2, "status": "healthy"},
        }
        return scores.get(game_name, {"score": 0.5, "status": "unknown"})

    @tool_decorator
    def get_top_issues(game_name: str) -> dict:
        """
        Get top community issues for a game.
        Use this when you need to know what players are complaining about.
        
        Args:
            game_name: Name of the game
        """
        issues = {
            "Marvel Rivals": ["balance", "matchmaking", "map rotation"],
            "Valorant": ["ranked system", "anti-cheat"],
        }
        return issues.get(game_name, ["no data"])
    
    tools = [get_game_health_score, get_top_issues]

    agent = create_react_agent(llm, tools)
    result = agent.invoke({
        "messages": [HumanMessage(
            content = "Compare Marvel Rivals and Valorant health scores and list issues for both"
        )]
    })

    print(f"Final answer: {result['messages'][-1].content}")
    print(f"Total messages: {len(result['messages'])}")

    for msg in result['messages']:
        print(f" {type(msg).__name__}: {str(msg.content)[:60]}...")

#Block 5 — APIS agent prototype

def apis_agent_prototype():
    """
    Prototype of the APIS multi-agent architecture.
    Shows how the five APIS agents will be structured in LangGraph.
    Mock data — real data sources connect on Day 10.
    """
    from langgraph.prebuilt import create_react_agent
    from langgraph.graph import MessagesState

    # APIS Tool prototypes — will connect to real data on Day 10
    @tool_decorator
    def ingest_reddit_posts(game_name: str, limit: int = 20) -> list:
        """
        Ingest recent posts from the game's subreddit.
        Use this to get raw community feedback data.
        Args:
            game_name: Name of the game
            limit: Number of posts to retrieve
        """
        return [
            {"text": f"Iron Fist is still broken after patch 1.3", "score": 450},
            {"text": f"Luna Snow nerf was way too aggressive", "score": 312},
            {"text": f"New map is amazing, best addition yet", "score": 289},
            {"text": f"Matchmaking at high rank is awful", "score": 276},
            {"text": f"Season 2 ranked reset feels unfair", "score": 198},
        ]
    
    @tool_decorator
    def extract_signals_from_posts(posts_json: list) -> list:
        """
        Extract structured behavioral signals from community posts.
        Use this after ingesting posts to get structured analysis.
        Args:
            posts_json: JSON string of posts to analyze
        """
        # Mock structured extraction
        return [
            {"topic": "Iron Fist", "sentiment": "negative",
             "type": "balance_complaint", "intensity": 9},
            {"topic": "Luna Snow", "sentiment": "negative",
             "type": "balance_complaint", "intensity": 8},
            {"topic": "New map", "sentiment": "positive",
             "type": "praise", "intensity": 7},
            {"topic": "Matchmaking", "sentiment": "negative",
             "type": "feature_request", "intensity": 8},
        ]
    
    @tool_decorator
    def query_patch_changes(hero_name: str) -> str:
        """
        Query patch notes for changes to a specific hero.
        Use this to correlate community sentiment with patch changes.
        Args:
            hero_name: Full name of the hero
        """
        changes = {
        "Iron Fist": "Damage increased from 45 to 52 per hit. Dragon's Touch cooldown reduced from 8s to 6s. Wall-running speed increased by 10%.",
        "Luna Snow": "Absolute Zero ultimate duration reduced from 6s to 4s. Healing output on Ice Arts reduced by 8%.",
        "Storm": "Omega Hurricane damage increased by 12%. Atmo-Blast projectile speed increased by 15%.",
        }
        return changes.get(
            hero_name,
            f"No patch changes found for {hero_name} in patch 1.3"
        )

    @tool_decorator
    def calculate_patch_impact(
        hero_name: str,
        pre_patch_sentiment: str,
        post_patch_sentiment: str
    ) -> dict:
        """
        Calculate the impact of patch changes on community sentiment.
        Use this to determine if a patch change improved or worsened reception.
        Args:
            hero_name: Name of the hero
            pre_patch_sentiment: Sentiment before patch (positive/negative/neutral)
            post_patch_sentiment: Sentiment after patch (positive/negative/neutral)
        """
        impact_map = {
            ("positive", "negative"): "patch caused backlash",
            ("negative", "positive"): "patch improved reception",
            ("negative", "negative"): "patch did not resolve issues",
            ("positive", "positive"): "patch maintained positive reception"
        }
        impact = impact_map.get(
            (pre_patch_sentiment, post_patch_sentiment),
            "mixed_impact"
        )
        return {
            "hero": hero_name,
            "impact": impact,
            "pre": pre_patch_sentiment,
            "post": post_patch_sentiment
        }
    
    tools = [
        ingest_reddit_posts,
        extract_signals_from_posts,
        query_patch_changes,
        calculate_patch_impact
    ]

    system_prompt = """You are APIS — the Autonomous Player Intelligence System.
    Your job is to analyze gaming community signals and produce intelligence briefs for game studios.
    
    For any game analysis task:
    1. First ingest recent community posts
    2. Extract structured signals from those posts  
    3. For top complained-about heroes, query what changed in the patch
    4. Calculate patch impact for those heroes
    5. Summarize your findings as a structured intelligence brief
    
    Always be specific with numbers and cite which signals support your conclusions."""

    agent = create_react_agent(
        llm,
        tools,
        prompt = system_prompt
    )

    print("Running APIS agent prototype...\n")
    result = agent.invoke({
        "messages": [HumanMessage(
            content = "Analyze the Marvel Rivals community after patch 1.3 and give me an intelligence brief"
        )] 
    })

    print("=== APIS Intelligence Brief ===")
    print(result["messages"][-1].content)
    print(f"\nTotal reasoning steps taken: {len(result['messages'])}")


if __name__ == "__main__":
    """
    print("\n--- Block 1: State, Nodes, Edges ---")
    state_nodes_edges()
    print("\n--- Block 2: Conditional Edges ---")
    cond_edges()
    print("\n--- Block 3: MessagesState Tool Loop ---")
    messages_state_tools()
    print("\n--- Block 4: create_react_agent ---")
    crt_react_agent()
    """
    print("\n--- Block 5: APIS Agent Prototype ---")
    apis_agent_prototype()