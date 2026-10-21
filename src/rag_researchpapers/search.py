import json
import os

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

load_dotenv()
if not os.environ.get("GOOGLE_API_KEY"):
    raise RuntimeError("GOOGLE_API_KEY is missing.")

# Open the existing drawer (must match what main.py used)
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
vector_store = Chroma(
    collection_name="papers",
    embedding_function=embeddings,
    persist_directory="./chroma_db",
)
print("Cards in drawer:", vector_store._collection.count())

# The chat model (this line was missing)
llm = ChatGoogleGenerativeAI(model="gemini-3.8-flash", timeout=90, max_retries=3)

# Load the notebook from the last session, if it exists
HISTORY_FILE = "history.json"

if os.path.exists(HISTORY_FILE):
    with open(HISTORY_FILE, "r", encoding="utf-8") as f:
        history = json.load(f)
    print("Loaded", len(history), "earlier messages.")
else:
    history = []

while True:
    question = input("\nAsk a question (or type 'quit'): ")
    if question.strip().lower() == "quit":
        break

    # 1. Turn follow-ups like "explain that more simply" into a standalone question
    if history:
        convo = "\n".join(f"{role}: {text}" for role, text in history[-4:])
        rewrite_prompt = f"""Rewrite the follow-up question as a standalone question, using the conversation for context.
If the follow-up is already a complete, standalone question on its own, return it UNCHANGED.
Never add a topic that the follow-up does not refer to. Return only the question.

Conversation:
{convo}

Follow-up: {question}"""
        search_query = llm.invoke(rewrite_prompt).text.strip()
        print("Searching for:", search_query)
    else:
        search_query = question

    # 2. Find the closest cards
    docs = vector_store.similarity_search(search_query, k=3)
    context = "\n\n".join(
        f"[{d.metadata.get('paper', 'unknown')}, page {d.metadata['page'] + 1}] {d.page_content}"
        for d in docs
    )

    # 3. Ask Gemini to answer from those cards only
    prompt = f"""You are a research paper assistant. Use ONLY the context below for facts.
You may explain or simplify that content in your own words if the question asks for it.
If the facts are not in the context, say so. Mention the page numbers you used.
Also say which paper (by name) each fact came from.

Context:
{context}

Question: {search_query}"""

    response = llm.invoke(prompt)
    print(response.text)

    # 4. Remember the conversation (original question, not the rewritten one)
    history.append(("user", question))
    history.append(("assistant", response.text))

    # 5. Save the notebook to disk after every answer
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)