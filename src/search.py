import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from src.vectorstore import FaissVectorStore
from src.data_loader import load_all_documents

load_dotenv()

class RAGSearch:
    def __init__(
        self,
        persist_dir: str = "faiss_store",
        embedding_model: str = "all-MiniLM-L6-v2",
        llm_model: str = "llama-3.1-8b-instant"  # ✅ FIXED MODEL
    ):
        self.vectorstore = FaissVectorStore(persist_dir, embedding_model)

        # Load or Build
        if not self.vectorstore.load():
            docs = load_all_documents("data")
            self.vectorstore.build_from_documents(docs)

        # Proper Groq initialization
        self.llm = ChatGroq(
            model=llm_model,
            groq_api_key=os.getenv("GROQ_API_KEY")
        )

        print(f"[INFO] Groq LLM initialized: {llm_model}")

    # ---------------- SEARCH + SUMMARIZE ----------------
    def search_and_summarize(self, query: str, top_k: int = 5) -> str:
        results = self.vectorstore.query(query, top_k=top_k)

        texts = [r["metadata"].get("text", "") for r in results if r["metadata"]]
        context = "\n\n".join(texts)

        if not context:
            return "No relevant documents found."

        prompt = f"""
You are an AI assistant. Answer the question using ONLY the context below.

Question:
{query}

Context:
{context}

Answer:
"""

        response = self.llm.invoke([
            HumanMessage(content=prompt)
        ])

        return response.content


# Example usage
if __name__ == "__main__":
    rag_search = RAGSearch()
    query = "What is attention mechanism?"
    summary = rag_search.search_and_summarize(query, top_k=3)
    print("\nAnswer:\n", summary)