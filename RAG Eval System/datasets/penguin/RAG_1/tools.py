from .indexing import vectore_store
from langchain.tools import tool


def make_search_tool(k: int, searches: list):
    """Build the PDF search tool for one question.

    Each search returns k chunks and is recorded in `searches`, so the caller
    has the exact text the model was shown.
    """

    @tool
    def collecting_info(query: str) -> str:
        """
        Search the PDF knowledge base and return relevant information
        for the user's question
        """
        docs = vectore_store.similarity_search(query, k=k)
        chunks = [doc.page_content for doc in docs]

        searches.append({"query": query, "chunks": chunks})

        return "\n\n".join(chunks)

    return collecting_info
