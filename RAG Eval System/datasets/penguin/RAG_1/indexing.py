from pathlib import Path

from dotenv import load_dotenv
from .file_reader import extract_paragraphs
from .retry import with_retries
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

EMBEDDING_MODEL = "gemini-embedding-001"

embedding = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
vectore_store = InMemoryVectorStore(embedding)

PDF = Path(__file__).resolve().parent.parent / "pdfs" / "Penguins_ACL.pdf"

chunks = extract_paragraphs(PDF)
with_retries(lambda: vectore_store.add_texts(texts=chunks), EMBEDDING_MODEL)
print(f"indexed {len(chunks)} chunks")
