# RAG assistant for research papers

Ask questions about research papers from the terminal. Answers are drawn from the indexed pages and name the paper and page.

## How it works

1. `main.py` loads each PDF, splits it into 1,000-character chunks with 200 characters of overlap and stores Gemini embeddings in a local ChromaDB collection. Chunks are added in batches, with a pause between them to stay within the free-tier rate limit.
2. `search.py` retrieves the 3 closest chunks for a question and asks Gemini to answer using only those, citing the paper and page.
3. A follow-up question is first rewritten into a standalone search query using the last four messages. The chat history is saved to `history.json`.

## Setup

You need Python 3.11 or later, [uv](https://docs.astral.sh/uv/) and a Google API key.

Create a `.env` file in the repository root:

    GOOGLE_API_KEY=your-key

Then, from the repository root:

    uv sync
    uv run python src/rag_researchpapers/main.py paper1.pdf paper2.pdf
    uv run python src/rag_researchpapers/search.py

The first command indexes your PDFs. The second starts the chat; type `quit` to leave.

## Limits

There is no evaluation set yet, so answer accuracy has not been measured.
