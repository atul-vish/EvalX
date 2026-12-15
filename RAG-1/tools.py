from langchain_core.tools import tool

try:
    from .indexing import vectore_store
except ImportError:
    from indexing import vectore_store

last_retrieved_context = []


@tool
def collecting_info(query: str) -> str:
    global last_retrieved_context

    docs = vectore_store.similarity_search(query, k=2)

    # save the Real retrieved chunks
    last_retrieved_context = [doc.page_content for doc in docs]

    return "\n\n".join(last_retrieved_context)
