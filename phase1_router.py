"""
Phase 1 - Vector Based Persona Matching
Using ChromaDB to store bot personas and match them to posts
"""

import chromadb
from chromadb.utils import embedding_functions

# our three bot personas from the assignment
BOT_PERSONAS = {
    "bot_a": {
        "name": "Tech Maximalist",
        "persona": "I believe AI and crypto will solve all human problems. I am highly optimistic about technology, Elon Musk, and space exploration. I dismiss regulatory concerns."
    },
    "bot_b": {
        "name": "Doomer / Skeptic",
        "persona": "I believe late-stage capitalism and tech monopolies are destroying society. I am highly critical of AI, social media, and billionaires. I value privacy and nature."
    },
    "bot_c": {
        "name": "Finance Bro",
        "persona": "I strictly care about markets, interest rates, trading algorithms, and making money. I speak in finance jargon and view everything through the lens of ROI."
    },
}


def setup_vector_store():
    """sets up chromadb and loads the bot personas into it"""

    # using sentence transformers for embeddings (free, runs locally)
    embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )

    # in-memory chromadb client (no need for a server)
    client = chromadb.Client()

    # create a collection for our bots
    collection = client.get_or_create_collection(
        name="bot_personas",
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"}  # cosine similarity
    )

    # add each bot persona
    ids = list(BOT_PERSONAS.keys())
    documents = [BOT_PERSONAS[bid]["persona"] for bid in ids]
    metadatas = [{"name": BOT_PERSONAS[bid]["name"]} for bid in ids]

    collection.add(ids=ids, documents=documents, metadatas=metadatas)
    print(f"Added {len(ids)} bot personas to vector store")

    return collection


def route_post_to_bots(post_content: str, collection, threshold: float = 0.15):
    """
    Embeds the post and finds bots that match above the threshold.
    
    NOTE: the assignment says 0.85 threshold but with the MiniLM model
    the similarity scores are way lower (like 0.1 to 0.4 range).
    so i had to lower it to get any matches at all.
    chromadb returns distance not similarity, so similarity = 1 - distance
    """

    # get all 3 bots sorted by similarity
    results = collection.query(query_texts=[post_content], n_results=3)

    matched = []

    for i, bot_id in enumerate(results["ids"][0]):
        dist = results["distances"][0][i]
        sim = 1 - dist  # convert distance to similarity

        bot = BOT_PERSONAS[bot_id]
        print(f"  {bot['name']} ({bot_id}) -> similarity: {sim:.4f}")

        if sim >= threshold:
            matched.append({
                "bot_id": bot_id,
                "name": bot["name"],
                "similarity": round(sim, 4),
            })

    return matched


# run this file directly to test phase 1
if __name__ == "__main__":
    print("=" * 60)
    print("PHASE 1: Vector-Based Persona Matching")
    print("=" * 60)

    collection = setup_vector_store()

    # some test posts to try
    test_posts = [
        "OpenAI just released a new model that might replace junior developers.",
        "Bitcoin hits $150k as ETF approvals flood the market.",
        "Social media is literally rotting kids' brains and nobody cares.",
        "The Fed just raised interest rates again, markets are dumping.",
        "Elon Musk announces new Mars mission with SpaceX Starship.",
    ]

    for post in test_posts:
        print(f"\nPost: \"{post}\"")
        matched = route_post_to_bots(post, collection, threshold=0.15)
        if matched:
            print(f"  -> Matched: {[b['name'] for b in matched]}")
        else:
            print("  -> No bots matched")
