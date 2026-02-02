import pymupdf4llm
from langchain_community.embeddings import HuggingFaceEmbeddings

from langchain_community.vectorstores import FAISS
# One line to perfect embedding-ready text
# md_text = pymupdf4llm.to_markdown("Jnana-Yoga-by-Swami-Vivekananda.pdf")

# # Split and embed directly
from langchain_text_splitters import RecursiveCharacterTextSplitter
# splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=80)
# docs = splitter.create_documents([md_text]) 

# print(type(docs)) 

# for doc in docs:
#     print(doc.page_content[0])



# import pymupdf4llm
# from langchain_community.embeddings import HuggingFaceEmbeddings
# from langchain_community.vectorstores import FAISS
# from langchain_text_splitters import RecursiveCharacterTextSplitter

# def load_pdf_for_rag(pdf_path):
#     """Load PDF and convert to documents for RAG"""
#     # Convert PDF to markdown
#     md_text = pymupdf4llm.to_markdown(pdf_path)
    
#     #print("ewwegf",md_text)
#     # Split text into chunks
#     splitter = RecursiveCharacterTextSplitter(
#         chunk_size=400,
#         chunk_overlap=80,
#         separators=["\n\n", "## ", "### ", "\n", ". "]
#     )
    
#     # Create documents from markdown text
#     list_of_documents = splitter.create_documents([md_text])
#     print(type(list_of_documents))
#     main_Data = []
#     # Optional: Print documents for debugging
#     print(f"Created {len(list_of_documents)} document chunks")
#     for do in list_of_documents:
#         #print(do.page_content)
#         data = do.page_content
#         main_Data.append(data)

#         print("#@#$",data)
   
#     return main_Data


# # Single string -> Documents

# # embeddings = HuggingFaceEmbeddings(
# #     model_name="BAAI/bge-base-en-v1.5"
# # )
# res = load_pdf_for_rag("Jnana-Yoga-by-Swami-Vivekananda.pdf")
# # Your existing FAISS code works unchanged
# print("$$$", res[1])
# print(res[0].page_content) 
# vector_stores = FAISS.from_documents(data, embeddings)

# vector_store.save_local("./faiss_pdf")
# print("✅ FAISS vector store saved")


import pymupdf4llm
import re
from config import Gemini_key
import fitz
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from langchain_core.documents import Document

# def load_pdf_for_rag(pdf_path):
#     """Load PDF, convert to markdown, and split into LangChain Documents"""

#     # Convert PDF to markdown
#     md_text = pymupdf4llm.to_markdown(pdf_path)

#     # Split into chunks
#     splitter = RecursiveCharacterTextSplitter(
#         chunk_size=400,
#         chunk_overlap=80,
#         separators=["\n\n", "## ", "### ", "\n", ". "]
#     )

#     documents = splitter.create_documents([md_text])

#     print(f"✅ Created {len(documents)} chunks")
#     return documents

# def load_pdf_for_rag(pdf_path):
#     page_chunks = pymupdf4llm.to_markdown(pdf_path, page_chunks=True)
#     documents = []

#     for page_num, chunk in enumerate(page_chunks):
#         text = chunk.get("text") or chunk.get("markdown", "")
#         if not text.strip():
#             continue

#         documents.append(
#             Document(
#                 page_content=text,
#                 metadata={
#                     "page": page_num + 1,
#                     "source": pdf_path,
#                 }
#             )
#         )

#     return documents








# def normalize_text(text: str) -> str:
#     """Clean markdown and slide artifacts for embeddings."""
#     if not text:
#         return ""

#     # Remove markdown formatting
#     text = re.sub(r"\*\*", "", text)
#     text = re.sub(r"#+\s*", "", text)

#     # Normalize whitespace
#     text = re.sub(r"\n{2,}", " ", text)
#     text = re.sub(r"\s+", " ", text)

#     return text.strip()


# def is_good_chunk(text: str, min_words: int = 0) -> bool:
#     """Filter out weak or non-semantic chunks."""
#     return len(text.split()) >= min_words


# def load_pdf_for_rag(pdf_path: str):
#     """
#     Load PDF and return embedding-ready LangChain Documents.
#     Optimized for decks / PPT-style PDFs.
#     """
#     page_chunks = pymupdf4llm.to_markdown(pdf_path, page_chunks=True)
#     print("$$$$",page_chunks)
#     final_documents = []
#     buffer_text = ""
#     buffer_meta = None

#     for page_idx, chunk in enumerate(page_chunks):
#         raw_text = chunk.get("text") or chunk.get("markdown", "")
#         clean_text = normalize_text(raw_text)
#       #  print("%%%%%%%%",clean_text)
#         if not clean_text:
#             continue

#         # Merge very small slides with the next one
#         if len(clean_text.split()) < 1:
#             buffer_text += " " + clean_text
#             buffer_meta = {
#                 "page": page_idx + 1,
#                 "source": pdf_path,
#             }
#             continue

#         # Attach buffered text if present
#         if buffer_text:
#             clean_text = buffer_text + " " + clean_text
#             buffer_text = ""

#         if not is_good_chunk(clean_text):
#             continue

#         final_documents.append(
#             Document(
#                 page_content=clean_text,
#                 metadata={
#                     "page": page_idx + 1,
#                     "source": pdf_path,
#                     "type": "slide",
#                 },
#             )
#         )

#     print(f"✅ Created {len(final_documents)} embedding-ready documents")
#     return final_documents


def normalize_text(text: str) -> str:
    """Clean markdown and slide artifacts for embeddings."""
    if not text:
        return ""

    # Remove markdown formatting
    text = re.sub(r"\*\*", "", text)
    text = re.sub(r"#+\s*", "", text)

    # Normalize whitespace
    text = re.sub(r"\n{2,}", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def is_good_chunk(text: str, min_words: int = 0) -> bool:
    """Filter weak / non-semantic chunks."""
    return len(text.split()) >= min_words


def load_pdf_for_rag(pdf_path: str):
    """
    Load PDF and return embedding-ready LangChain Documents.
    Optimized for PPT / deck-style PDFs.
    """

    doc = fitz.open(pdf_path)
    page_chunks = pymupdf4llm.to_markdown(pdf_path, page_chunks=True)

    final_documents = []
    buffer_text = ""

    for page_idx, chunk in enumerate(page_chunks):
        raw_text = chunk.get("text") or chunk.get("markdown", "")
        clean_text = normalize_text(raw_text)

        # 🔹 Fallback: force PyMuPDF if pymupdf4llm fails (IMPORTANT)
        if not clean_text:
            fallback_text = normalize_text(
                doc[page_idx].get_text("text")
            )
            clean_text = fallback_text

        if not clean_text:
            continue

        word_count = len(clean_text.split())

        # 🔹 Buffer very small slides (titles, headers, etc.)
        if word_count < 0:
            buffer_text += " " + clean_text
            continue

        # 🔹 Attach buffered content
        if buffer_text:
            clean_text = buffer_text.strip() + " " + clean_text
            buffer_text = ""

        if not is_good_chunk(clean_text):
            continue

        final_documents.append(
            Document(
                page_content=clean_text,
                metadata={
                    "page": page_idx + 1,
                    "source": pdf_path,
                    "type": "slide",
                },
            )
        )

    # 🔹 Flush leftover buffer (last page case)
    if buffer_text.strip():
        final_documents.append(
            Document(
                page_content=buffer_text.strip(),
                metadata={
                    "page": "buffered",
                    "source": pdf_path,
                    "type": "slide",
                },
            )
        )

    print(f"✅ Created {len(final_documents)} embedding-ready documents")
    return final_documents




# def create_faiss_index(documents):
#     """Create FAISS vector store"""

#     embeddings = HuggingFaceEmbeddings(
#         model_name="BAAI/bge-base-en-v1.5"
#     )

#     vector_store = FAISS.from_documents(
#         documents=documents,
#         embedding=embeddings
#     )

#     # Save locally
#     vector_store.save_local("faiss_pdfdcnx_index")
#     print("✅ FAISS index saved")

#     return vector_store



def create_faiss_index(documents):
    """Create FAISS vector store using Gemini embeddings"""

    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001",
        api_key=Gemini_key

    vector_store = FAISS.from_documents(
        documents=documents,
        embedding=embeddings
    )

    # Save locally
    vector_store.save_local("faiss_pdfnx_index")
    print("✅ FAISS index saved using Gemini embeddings")

    return vector_store




docs = load_pdf_for_rag("nagan.ai + Deck.pdf")
print(docs)
faiss_db = create_faiss_index(docs)

