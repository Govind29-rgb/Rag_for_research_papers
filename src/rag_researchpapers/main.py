import os
import sys
from pathlib import Path
import time
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()
if not os.environ.get("GOOGLE_API_KEY"):
    raise RuntimeError("GOOGLE_API_KEY is missing. Add it to the project .env file.")

# PDFs to index are passed on the command line
PDF_PATHS = sys.argv[1:]
if not PDF_PATHS:
    raise SystemExit("Usage: python src/rag_researchpapers/main.py paper1.pdf [paper2.pdf ...]")

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
vector_store = Chroma(
    collection_name="papers",
    embedding_function=embeddings,
    persist_directory="./chroma_db",
)

for pdf_path in PDF_PATHS:
    paper_name = Path(pdf_path).stem

    pages = PyPDFLoader(pdf_path).load()
    for p in pages:
        p.metadata["paper"] = paper_name

    chunks = text_splitter.split_documents(pages)
    ids = [f"{paper_name}-p{c.metadata['page']}-{i}" for i, c in enumerate(chunks)]

    # free model allows 100 embeddings per minute, so we batch them and sleep between batches
    BATCH = 50
    for start in range(0, len(chunks), BATCH):
        vector_store.add_documents(
            documents=chunks[start:start + BATCH],
            ids=ids[start:start + BATCH],
        )
        print(f"  stored {min(start + BATCH, len(chunks))}/{len(chunks)}")
        time.sleep(40)
    print(f"{paper_name}: {len(pages)} pages -> {len(chunks)} chunks indexed.")

print("Cards in drawer:", vector_store._collection.count())
