from src.data_loader import load_all_documents
from src.vectorstore import FaissVectorStore
from src.search import RAGSearch

if __name__ == "__main__":
    
    docs = load_all_documents("data")
    store = FaissVectorStore("faiss_store")
    if not store.load():
        print("[INFO] Creating new FAISS index...")
    store.build_from_documents(docs)
    rag_search = RAGSearch()
    query = "Propositional logic in Artificial intelligence?"
    summary = rag_search.search_and_summarize(query, top_k=3)
    print("Summary:", summary)