import os
import pickle
from typing import List, Optional

from rank_bm25 import BM25Okapi

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv

load_dotenv()


Gemini_key = os.getenv("GEMINI_KEY")
# =========================
# 1) LOAD DENSE INDEX
# =========================
class DenseRetriever:
    def __init__(self, faiss_path: str, embedding_model: str):
      #  self.embeddings = HuggingFaceEmbeddings(model_name=embedding_model)

        self.embeddings = GoogleGenerativeAIEmbeddings(model=embedding_model, api_key=Gemini_key)
        self.db = FAISS.load_local(
            faiss_path,
            self.embeddings,
            allow_dangerous_deserialization=True
        )

    def search(self, query: str, k: int = 6) -> List[Document]:
        return self.db.similarity_search(query, k=k)


# =========================
# 2) LOAD BM25 RETRIEVER
# =========================
class BM25Retriever:
    def __init__(self, chunks: List[Document]):
        self.chunks = chunks
        self.tokenized = [self._tokenize(c.page_content) for c in chunks]
        self.bm25 = BM25Okapi(self.tokenized)

    def _tokenize(self, text: str) -> List[str]:
        return text.lower().split()

    def search(self, query: str, k: int = 6) -> List[Document]:
        scores = self.bm25.get_scores(self._tokenize(query))
        top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [self.chunks[i] for i in top_idx]


# =========================
# 3) HYBRID STRATEGIES
# =========================
class RetrievalStrategies:
    """
    Different retrieval modes:
    - dense_only
    - bm25_only
    - hybrid_union
    - hybrid_priority_dense
    """

    def __init__(self, dense: DenseRetriever, bm25: BM25Retriever):
        self.dense = dense
        self.bm25 = bm25

    def _dedupe(self, docs: List[Document]) -> List[Document]:
        seen = set()
        final = []
        for d in docs:
            key = d.page_content[:250]
            if key not in seen:
                final.append(d)
                seen.add(key)
        return final

    def dense_only(self, query: str, k: int = 6) -> List[Document]:
        return self.dense.search(query, k=k)

    def bm25_only(self, query: str, k: int = 6) -> List[Document]:
        return self.bm25.search(query, k=k)

    def hybrid_union(self, query: str, k_dense: int = 6, k_bm25: int = 6) -> List[Document]:
        dense_docs = self.dense.search(query, k=k_dense)
        bm25_docs = self.bm25.search(query, k=k_bm25)
        return self._dedupe(dense_docs + bm25_docs)

    def hybrid_priority_dense(self, query: str, k_dense: int = 8, k_bm25: int = 4) -> List[Document]:
        dense_docs = self.dense.search(query, k=k_dense)
        bm25_docs = self.bm25.search(query, k=k_bm25)
        return self._dedupe(dense_docs + bm25_docs)


# =========================
# 4) ANSWER GENERATOR
# =========================
class RAGAnswerer:
    def __init__(self, llm_model: str = ""):
        self.llm = init_chat_model("google_genai:gemini-2.5-pro")

    

        self.prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are a high-accuracy PDF RAG assistant.\n"
             "Rules:\n"
             "- Use ONLY the given context.\n"
             "- If missing, say: Not found in PDF context.\n"
             "- Give short and direct answers.\n"
             "- Add chunk references like (Chunk 1), (Chunk 2).\n"),
            ("human",
             "Question: {query}\n\nContext:\n{context}")
        ])

    def build_context(self, docs: List[Document]) -> str:
        blocks = []
        for i, d in enumerate(docs, 1):
            blocks.append(f"--- CHUNK {i} ---\n{d.page_content}")
        return "\n\n".join(blocks)

    def answer(self, query: str, docs: List[Document]) -> str:
        context = self.build_context(docs)
        chain = self.prompt | self.llm
        return chain.invoke({"query": query, "context": context}).content


# =========================
# MAIN CHAT APP
# =========================
def main():
    store_dir = "studio1"
    faiss_path = os.path.join(store_dir, "faiss_dense")
    bm25_path = os.path.join(store_dir, "bm25.pkl")

    #embedding_model = "BAAI/bge-base-en-v1.5"
    #embedding_model = "gemini-embedding-001"
    embedding_model = "models/embedding-001"
      #GoogleGenerativeAIEmbeddings(model="gemini-embedding-001", api_key=Gemini_key)
    # llm_model = "llama-3.1-70b-versatile"
    os.environ["GOOGLE_API_KEY"] = os.getenv("GEMINI_KEY")

    llm_model = init_chat_model("google_genai:gemini-2.5-pro")

    print("✅ Loading dense FAISS...")
    dense = DenseRetriever(faiss_path, embedding_model)

    print("✅ Loading BM25 chunks...")
    with open(bm25_path, "rb") as f:
        chunks: List[Document] = pickle.load(f)

    bm25 = BM25Retriever(chunks)
    strategies = RetrievalStrategies(dense, bm25)
    answerer = RAGAnswerer(llm_model)

    print("\n🎯 Ready for Chat!")
    print("Commands:")
    print("  /dense   -> dense only")
    print("  /bm25    -> bm25 only")
    print("  /hybrid  -> hybrid union (best)")
    print("  /exit    -> quit\n")

    mode = "hybrid"

    while True:
        user_input = input(f"[mode={mode}] Ask: ").strip()

        if user_input.lower() == "/exit":
            break

        if user_input.lower() == "/dense":
            mode = "dense"
            continue

        if user_input.lower() == "/bm25":
            mode = "bm25"
            continue

        if user_input.lower() == "/hybrid":
            mode = "hybrid"
            continue

        query = user_input

        # Retrieve
        if mode == "dense":
            docs = strategies.dense_only(query, k=4)
        elif mode == "bm25":
            docs = strategies.bm25_only(query, k=4)
        else:
            docs = strategies.hybrid_union(query, k_dense=4, k_bm25=4)

        # Answer
        answer = answerer.answer(query, docs)
        print("\n--- ANSWER ---")
        print(answer)
        print("--------------\n")


if __name__ == "__main__":
    main()
