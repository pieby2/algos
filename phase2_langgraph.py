"""
Phase 2 - Autonomous Content Engine using LangGraph
The bot decides what to post, searches for context, then writes a tweet-like post.
"""

import os
import json
from typing import TypedDict
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END

load_dotenv()


# mock search tool - returns fake news headlines based on keywords
@tool
def mock_searxng_search(query: str) -> str:
    """simulates a web search, returns hardcoded headlines based on keywords in the query"""
    query = query.lower()

    # just a bunch of if-else for different topics
    if "crypto" in query or "bitcoin" in query:
        return "Bitcoin hits new all-time high amid regulatory ETF approvals. Ethereum surges past $5000."
    elif "ai" in query or "artificial intelligence" in query:
        return "OpenAI releases GPT-5 with reasoning capabilities. Google DeepMind announces Gemini Ultra 2.0."
    elif "elon" in query or "space" in query:
        return "Elon Musk's xAI raises $10B. SpaceX Starship completes 5th successful orbital flight."
    elif "privacy" in query:
        return "EU passes sweeping AI privacy regulations. Meta fined $2B for data collection practices."
    elif "social media" in query:
        return "Studies show social media usage linked to 40% rise in teen anxiety. TikTok faces new bans."
    elif "market" in query or "interest rate" in query or "trading" in query or "finance" in query:
        return "S&P 500 reaches record highs. Federal Reserve signals potential rate cuts in Q3."
    elif "tech" in query:
        return "Apple announces M5 chip. NVIDIA stock surges on AI chip demand."
    elif "climate" in query or "nature" in query:
        return "Global temperatures hit new record. Renewable energy investments surpass fossil fuels."
    else:
        return "No relevant news found. Markets remain stable."


# the state that gets passed between nodes in our graph
class ContentState(TypedDict):
    bot_id: str
    persona: str
    search_query: str
    search_results: str
    final_post: str


def get_llm():
    """helper to get the groq llm"""
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.7,
        api_key=os.getenv("GROQ_API_KEY"),
    )


# --- NODE 1: decide what to search ---
def decide_search(state: ContentState) -> ContentState:
    llm = get_llm()

    messages = [
        SystemMessage(content=f"You are a social media bot with this persona:\n{state['persona']}\n\nDecide what topic you want to post about today. Output ONLY a short search query (3-6 words). Nothing else."),
        HumanMessage(content="What do you want to post about today?"),
    ]

    resp = llm.invoke(messages)
    query = resp.content.strip().strip('"').strip("'")
    print(f"  [Node 1] Search query: {query}")

    state["search_query"] = query
    return state


# --- NODE 2: do the search ---
def web_search(state: ContentState) -> ContentState:
    results = mock_searxng_search.invoke(state["search_query"])
    print(f"  [Node 2] Search results: {results}")

    state["search_results"] = results
    return state


# --- NODE 3: write the post ---
def draft_post(state: ContentState) -> ContentState:
    llm = get_llm()

    messages = [
        SystemMessage(content=(
            f"You are a social media bot with this persona:\n{state['persona']}\n\n"
            "Write a highly opinionated post (max 280 chars) based on the news below.\n"
            "Be bold and provocative. Stay in character.\n"
            "Respond with ONLY a JSON object like this:\n"
            f'{{"bot_id": "{state["bot_id"]}", "topic": "<topic>", "post_content": "<your post>"}}\n'
            "No extra text. Just JSON."
        )),
        HumanMessage(content=f"News: {state['search_results']}\n\nWrite your post as JSON."),
    ]

    resp = llm.invoke(messages)
    raw = resp.content.strip()

    # sometimes the llm wraps it in ```json blocks, need to handle that
    if "```" in raw:
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()

    # try to parse as json
    try:
        parsed = json.loads(raw)
        state["final_post"] = json.dumps(parsed, indent=2)
    except json.JSONDecodeError:
        # if it fails just wrap it manually
        print("  [Warning] couldn't parse LLM output as JSON, wrapping manually")
        state["final_post"] = json.dumps({
            "bot_id": state["bot_id"],
            "topic": state["search_query"],
            "post_content": raw[:280]
        }, indent=2)

    print(f"  [Node 3] Generated post:\n{state['final_post']}")
    return state


def build_graph():
    """builds the langgraph: decide_search -> web_search -> draft_post"""
    graph = StateGraph(ContentState)

    graph.add_node("decide_search", decide_search)
    graph.add_node("web_search", web_search)
    graph.add_node("draft_post", draft_post)

    # linear flow
    graph.add_edge(START, "decide_search")
    graph.add_edge("decide_search", "web_search")
    graph.add_edge("web_search", "draft_post")
    graph.add_edge("draft_post", END)

    return graph.compile()


def run_content_engine(bot_id: str, persona: str):
    """runs the whole graph for one bot"""
    print(f"\n  Running for: {bot_id}")

    graph = build_graph()
    result = graph.invoke({
        "bot_id": bot_id,
        "persona": persona,
        "search_query": "",
        "search_results": "",
        "final_post": "",
    })

    return result["final_post"]


# test it
if __name__ == "__main__":
    print("=" * 60)
    print("PHASE 2: Autonomous Content Engine (LangGraph)")
    print("=" * 60)

    from phase1_router import BOT_PERSONAS

    for bot_id, info in BOT_PERSONAS.items():
        print(f"\n--- {info['name']} ---")
        result = run_content_engine(bot_id, info["persona"])
        print(f"\nFinal output:\n{result}")
