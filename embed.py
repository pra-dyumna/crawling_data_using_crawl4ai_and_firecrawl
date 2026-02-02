import os
import json
import pickle
from dataclasses import dataclass
from typing import List, Optional

import pymupdf4llm
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from langchain_community.document_loaders import UnstructuredPowerPointLoader

from config import Gemini_key

# =========================
# CONFIG
# =========================
@dataclass
class BuildConfig:
    pdf_path: str
    out_dir: str = "rag_store"
    faiss_dir: str = "faiss_dense"
    bm25_file: str = "bm25.pkl"
    chunks_file: str = "chunks.json"

    #embedding_model: str = "BAAI/bge-base-en-v1.5"
    embedding_model: str = "gemini-embedding-001"
    chunk_size: int = 1200
    chunk_overlap: int = 200


# =========================
# 1) PDF -> MARKDOWN TEXT
# =========================
class PDFTextExtractor:
    def extract_markdown(self, pdf_path: str) -> str:
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        md_text = pymupdf4llm.to_markdown(pdf_path)

        # basic cleanup
        md_text = md_text.replace("\x00", " ")
        md_text = md_text.replace("\t", " ")
        md_text = "\n".join([line.rstrip() for line in md_text.splitlines()])

        return md_text

class FileTextExtractor:
    def extract_text(self, file_path: str) -> str:
        ext = os.path.splitext(file_path)[1].lower()

        if ext == ".pdf":
            return PDFTextExtractor().extract_markdown(file_path)

        elif ext in [".ppt", ".pptx"]:
            loader = UnstructuredPowerPointLoader(file_path)
            docs = loader.load()
            full_text = "\n".join([d.page_content for d in docs])

            # cleanup
            full_text = full_text.replace("\x00", " ").replace("\t", " ")
            full_text = "\n".join([line.rstrip() for line in full_text.splitlines()])
            return full_text

        else:
            raise ValueError(f"Unsupported file type: {ext}")


# =========================
# 2) MARKDOWN -> DOCUMENTS
# =========================
class DocumentBuilder:
    def build(self, md_text: str, source: str) -> List[Document]:
        if not md_text.strip():
            return []
        return [Document(page_content=md_text, metadata={"source": source})]


# =========================
# 3) DOCUMENTS -> CHUNKS
# =========================
class Chunker:
    def __init__(self, chunk_size: int, chunk_overlap: int):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n# ", "\n## ", "\n### ", "\n\n", "\n", " ", ""],
        )

    def split(self, docs: List[Document]) -> List[Document]:
        return self.splitter.split_documents(docs)


# =========================
# 4) SAVE/LOAD CHUNKS (JSON)
# =========================
class ChunkStore:
    def save(self, chunks: List[Document], path: str):
        data = []
        for c in chunks:
            data.append({
                "page_content": c.page_content,
                "metadata": c.metadata
            })
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def load(self, path: str) -> List[Document]:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return [Document(page_content=x["page_content"], metadata=x["metadata"]) for x in data]


# =========================
# 5) DENSE VECTOR STORE (FAISS)
# =========================
class DenseIndex:
    def __init__(self, embedding_model: str):
       # self.embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
        self.embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001", api_key=Gemini_key)
        self.db: Optional[FAISS] = None


    def build(self, chunks: List[Document]) -> FAISS:
        self.db = FAISS.from_documents(chunks, self.embeddings)
        return self.db

    def save(self, path: str):
        if not self.db:
            raise ValueError("FAISS DB not built yet.")
        self.db.save_local(path)


# =========================
# MAIN BUILD PIPELINE
# =========================
def main():
    cfg = BuildConfig(
        pdf_path="Rebuzz Brand Deck.pptx",   # 👈 change this
        out_dir="Rebuzz",
    )

    os.makedirs(cfg.out_dir, exist_ok=True)
    faiss_path = os.path.join(cfg.out_dir, cfg.faiss_dir)
    bm25_path = os.path.join(cfg.out_dir, cfg.bm25_file)
    chunks_path = os.path.join(cfg.out_dir, cfg.chunks_file)

    print("✅ Step 1: Extract markdown from PDF...")
    # extractor = PDFTextExtractor()
    # md_text = extractor.extract_markdown(cfg.pdf_path)

    extractor = FileTextExtractor()
    md_text = extractor.extract_text(cfg.pdf_path)

    print("✅ Step 2: Build documents...")
    docs = DocumentBuilder().build(md_text, source=cfg.pdf_path)

    print("✅ Step 3: Chunk documents...")
    chunks = Chunker(cfg.chunk_size, cfg.chunk_overlap).split(docs)

    if not chunks:
        raise ValueError("No chunks created. PDF may be scanned (needs OCR).")

    print(f"✅ Total chunks: {len(chunks)}")

    print("✅ Step 4: Save chunks to JSON...")
    ChunkStore().save(chunks, chunks_path)

    print("✅ Step 5: Build FAISS dense index...")
    dense = DenseIndex(cfg.embedding_model)
    dense.build(chunks)

    print("✅ Step 6: Save FAISS index...")
    dense.save(faiss_path)

    print("✅ Step 7: Save BM25 token store...")
    # BM25 needs tokenized text -> we store chunks for BM25 usage later
    # easiest: store chunks list itself in pickle
    with open(bm25_path, "wb") as f:
        pickle.dump(chunks, f)

    print("\n🎉 DONE!")
    print("Saved files:")
    print(" - Dense FAISS:", faiss_path)
    print(" - BM25 chunks:", bm25_path)
    print(" - Chunks JSON :", chunks_path)


if __name__ == "__main__":
    main()
