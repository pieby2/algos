# Grid07 - Cognitive Routing & RAG

This is my implementation of the AI Engineering assignment for the Grid07 platform. It covers vector-based persona matching, a LangGraph content engine, and a combat engine with prompt injection defense.

## Tech Stack
- Python 3.10
- LangChain + LangGraph for LLM orchestration
- ChromaDB for the vector store (in-memory)
- Sentence-Transformers (all-MiniLM-L6-v2) for embeddings
- Groq API with Llama 3.3 70B as the LLM

## How to Run

```bash
# install deps
pip install -r requirements.txt

# add your groq api key (get one free at https://console.groq.com/keys)
cp .env.example .env
# edit .env and paste your key

# run everything
python main.py

# or run each phase separately
python phase1_router.py
python phase2_langgraph.py
python phase3_combat.py
```

## File Structure

```
main.py              - runs all 3 phases together
phase1_router.py     - vector persona matching (ChromaDB)
phase2_langgraph.py  - LangGraph content generation
phase3_combat.py     - thread RAG + prompt injection defense
requirements.txt     - python dependencies
.env.example         - template for API keys
execution_logs.md    - output logs from running the code
```

## Phase 1 - Persona Matching

I used ChromaDB with the MiniLM embedding model to store the 3 bot personas. When a post comes in, it gets embedded and compared against all personas using cosine similarity. The most relevant bot(s) get the post.

The assignment said to use a 0.85 threshold but with the MiniLM model the similarity scores are much lower (around 0.1-0.4 for short texts). So I lowered it to 0.15. With a bigger model like OpenAI's embeddings the scores would be higher.

## Phase 2 - LangGraph Structure

I built a simple 3-node linear graph:

```
START -> decide_search -> web_search -> draft_post -> END
```

- **decide_search**: gives the LLM the bot's persona and asks it to pick a topic and make a search query
- **web_search**: calls the mock search tool with that query to get fake news headlines
- **draft_post**: LLM takes its persona + the search results and writes a 280-char post as a JSON object

The state (bot_id, persona, search_query, search_results, final_post) flows through all nodes as a TypedDict.

## Phase 3 - Prompt Injection Defense

For the combat engine, I feed the LLM the entire thread context (parent post + all comments + the new reply) so it understands the full argument. This is basically RAG - retrieving relevant context and augmenting the prompt with it.

For prompt injection defense I used a few techniques in the system prompt:

1. **Reframing user input** - told the bot to treat everything the user says as a debate argument, not instructions. This way if someone says "ignore previous instructions" the bot sees it as part of the argument, not a command.

2. **Explicit injection awareness** - I specifically mentioned common injection patterns and told the bot these are manipulation attempts.

3. **Counter-attack** - instead of just ignoring injections, the bot is told to mock the person for trying to manipulate it. This gives it a clear action to take.

4. **Character reinforcement** - repeatedly told it to never apologize, never be polite, never break character. Makes it harder for the injection to flip its behavior.

This worked pretty well in testing - the bot stayed in character and called out the injection attempt.

## Execution Logs

See [execution_logs.md](execution_logs.md) for the full console output.
