from langchain_core.tools import tool
from langchain_community.tools import TavilySearchResults
from langchain_core.messages import HumanMessage, ToolMessage
from src.utils.llm import get_llm
from dotenv import load_dotenv
import json

load_dotenv()

llm = get_llm("gemini")

#Block 1 — Create custom tools with @tool

def custom_tools():
    """
    Create custom tools with @tool decorator.
    Understand what the decorator extracts from the function.
    """
    
    @tool
    def get_game_sentiment_score(game_name: str) -> dict:
        """
        Get the current community sentiment score for a game.
        Use this when you need to assess how players feel about a game overall.
        Returns a sentiment score and summary.
        
        Args:
            game_name: The name of the game to analyze
        """
        # Mock data — will be replaced with real Reddit data in APIS
        scores = {
            "Marvel Rivals": {"score": 7.2, "trend": "declining", "top_issue": "balance"},
            "Valorant": {"score": 6.8, "trend": "stable", "top_issue": "matchmaking"},
            "Apex Legends": {"score": 5.9, "trend": "declining", "top_issue": "monetization"},
        }
        return scores.get(game_name, {"score": 5.0, "trend": "unknown", "top_issue": "unknown"})

    @tool
    def get_patch_reception(game_name: str, patch_version: str) -> dict:
        """
        Get community reception data for a specific game patch.
        Use this when you need to know how players reacted to a specific patch.
        Returns sentiment breakdown and top community concerns.
        
        Args:
            game_name: The name of the game
            patch_version: The patch version string e.g. '1.3'
        """
        # Mock data — will be replaced with real ChromaDB query in APIS
        return {
            "game": game_name,
            "patch": patch_version,
            "positive_ratio": 0.42,
            "negative_ratio": 0.51,
            "neutral_ratio": 0.07,
            "top_concerns": ["Iron Fist overpowered", "Luna Snow nerfed too hard"],
            "top_praise": ["Map updates appreciated", "Bug fixes well received"]
        }
    
    @tool
    def get_top_complaints(game_name: str, limit: int = 5) -> list:
        """
        Get the top player complaints for a game ranked by frequency.
        Use this to identify the most pressing issues players are reporting.
        
        Args:
            game_name: The name of the game
            limit: Number of top complaints to return, default 5
        """
        complaints = {
            "Marvel Rivals": [
                "Iron Fist damage too high",
                "Matchmaking takes too long",
                "Map rotation is repetitive",
                "Luna Snow nerf was too aggressive",
                "Rank reset feels unfair"
            ]
        }
        return complaints.get(game_name, ["No data available."])[:limit]

    # Inspect what @tool extracted
    print(f"Tool name: {get_game_sentiment_score.name}")
    print(f"Tool description: {get_game_sentiment_score.description}")
    print(f"Tool schema: {json.dumps(get_game_sentiment_score.args_schema.schema(), indent=2)}")

    # Test invoking tools directly
    print("\nDirect tool invocation:")
    result = get_game_sentiment_score.invoke({"game_name": "Marvel Rivals"})
    print(f"Sentiment: {result}")

    result2 = get_top_complaints.invoke({"game_name": "Marvel Rivals", "limit": 3})
    print(f"Top 3 complaints: {result2}")

    return [get_game_sentiment_score, get_patch_reception, get_top_complaints]

#Block 2 — bind_tools and inspect AIMessage

def tool_binding(tools):
    """
    Bind tools to model and inspect what the AIMessage looks like
    when the model decides to call a tool.
    """
    #Bind tools to models
    model_with_tools = llm.bind_tools(tools)

    query = "What is the current sentiment score for Marvel Rivals?"
    print(f"Query: {query}")
    response = model_with_tools.invoke([HumanMessage(content = query)])
    print(f"\nAIMessage contents: '{response.content}'")
    print(f"\nAIMessage tool calls: '{response.tool_calls}'")

    if response.tool_calls:
        for tc in response.tool_calls:
            print(f"\nTool Call Detected:")
            print(f"  Name: {tc['name']}")
            print(f"  Args: {tc['args']}")
            print(f"  ID: {tc['id']}")
    
    return model_with_tools, response

#Block 3 — Execute the tool call manually

def execute_tool_call(tools, model_with_tools, ai_message):
    """
    Manually execute the tool call from Block 2.
    This shows exactly what happens between model deciding and final answer.
    """
    #Build a lookup map
    tools_map = {tool.name: tool for tool in tools}

    messages = [
        HumanMessage(content = "What is the current sentiment score for Marvel Rivals?"),
        ai_message
    ]

    # Step 1 — Execute each tool call
    for tool_call in ai_message.tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]
        tool_id = tool_call["id"]

        print(f"Executing tool: {tool_name} with args: {tool_args}. Tool id: {tool_id}")
        #Execute the actual tool
        tool_result = tools_map[tool_name].invoke(tool_args)
        print(f"Tool Results: {tool_result}")

        # Step 2 — Wrap result in ToolMessage
        tool_message = ToolMessage(
            content = str(tool_result),
            tool_call_id = tool_id
        )
        messages.append(tool_message)

    #Step 3 - Pass everything back to the model for final answer
    final_response = model_with_tools.invoke(messages)
    print(f"\nFinal Answer: {final_response.content}")

    return messages

def multiple_tools(tools, model_with_tools):
    """
    Model calls multiple tools in one response.
    Shows how the model can decide to use several tools simultaneously.
    """
    query = "Compare Marvel Rivals and Valorant sentiment scores and list the top 3 complaints for Marvel Rivals"
    print(f"Query: {query}")
    response = model_with_tools.invoke([HumanMessage(content = query)])
    print(f"Number of tool calls: {len(response.tool_calls)}")
    tools_map = {tool.name: tool for tool in tools}
    messages = [HumanMessage(content = query), response]

    for tool_call in response.tool_calls:
        result = tools_map[tool_call["name"]].invoke(tool_call["args"])
        messages.append(ToolMessage(
            content = str(result),
            tool_call_id = tool_call["id"]
         ))
        print(f"Executed: {tool_call['name']} -> {result}")
    
    final = model_with_tools.invoke(messages)
    print(f"\nFinal Answer: {final.content}")
    
# Block 5 — APIS tool prototype

def apis_tools():
    """
    Prototype of the tools that APIS agents will use.
    These will be connected to real data sources on Day 10.
    """
    @tool
    def query_patch_notes(hero_name: str, patch_version: str) -> str:
        """
        Query the patch notes database for changes to a specific hero.
        Use this when you need to know what changed for a hero in a patch.
        Returns the relevant patch note text for that hero.
        
        Args:
            hero_name: Full name of the hero e.g. 'Iron Fist'
            patch_version: Patch version string e.g. '1.3'
        """
        # This will call patch_rag_chain.query_patch_changes() in real APIS
        from src.ingestion.patch_rag_chain import query_patch_changes
        result = query_patch_changes(hero = hero_name, patch_version = patch_version)
        return result["answer"]

    @tool
    def calculate_sentiment_shift(positive_before: float, positive_after: float) -> dict:
        """
        Calculate the sentiment shift between pre and post patch.
        Use this to quantify how much community sentiment changed after a patch.
        
        Args:
            positive_before: Positive sentiment ratio before patch (0-1)
            positive_after: Positive sentiment ratio after patch (0-1)
        """
        shift = positive_after - positive_before
        direction = "Improved" if shift > 0 else "Declined"
        magnitude = "Significantly" if abs(shift) > 0.1 else "Slightly"
        return {
            "shift": shift,
            "direction": direction,
            "magnitude": magnitude,
            "Summary": f"Sentiment {magnitude} {direction} by {abs(round(shift * 100, 1))}%"
        }

    @tool
    def get_community_posts(
        game_name: str,
        topic: str,
        limit: int = 10
    ) -> list:
        """
        Retrieve community posts about a specific topic for a game.
        Use this when you need raw player feedback about a specific aspect of the game.
        
        Args:
            game_name: Name of the game
            topic: Topic to search for e.g. 'Iron Fist balance' or 'ranked matchmaking'
            limit: Number of posts to return, default 10
        """
        # Will connect to Reddit API via PRAW on Day 10
        return [
            {"text": f"Mock post about {topic} in {game_name}", "score": 150},
            {"text": f"Another community view on {topic}", "score": 89},
        ]

    apis_tools = [query_patch_notes, calculate_sentiment_shift, get_community_posts]
    # Show tool schemas
    print("APIS Tool Schemas:\n")
    for t in apis_tools:
        print(f"Tool: {t.name}")
        print(f"Description: {t.description[:80]}...")
        print(f"Args: {list(t.args_schema.schema()['properties'].keys())}")

    #Test calculate_sentiment_shift directly
    result = calculate_sentiment_shift.invoke({
        "positive_before": 0.4,
        "positive_after": 0.6
    })
    print(f"Sentiment shift results: {result}")

    return apis_tools


if __name__ == "__main__":
    print("\n--- Block 1: Custom Tools ---")
    tools = custom_tools()
    print("\n--- Block 2: Bind Tools ---")
    model_with_tools, ai_message = tool_binding(tools)
    print("\n--- Block 3: Execute Tool Call ---")
    messages = execute_tool_call(tools, model_with_tools, ai_message)
    print("\n--- Block 4: Multiple Tools ---")
    multiple_tools(tools, model_with_tools)
    print("\n--- Block 5: APIS Tools ---")
    apis_tools()