# import os
# import fitz
# import pymupdf4llm

# def extract_pdf_text_and_images(pdf_path, out_dir="images"):
#     os.makedirs(out_dir, exist_ok=True)

#     # 1) Extract markdown text with image references
#     md_text = pymupdf4llm.to_markdown(
#         pdf_path,
#         write_images=True,
#         image_path=out_dir
#     )

#     # 2) Extract images separately (better control)
#     doc = fitz.open(pdf_path)

#     image_paths = []
#     for page_index in range(len(doc)):
#         page = doc[page_index]
#         images = page.get_images(full=True)

#         for img_index, img in enumerate(images):
#             xref = img[0]
#             pix = fitz.Pixmap(doc, xref)

#             # Fix CMYK / alpha issues
#             if pix.n >= 5:
#                 pix = fitz.Pixmap(fitz.csRGB, pix)

#             img_name = f"page_{page_index+1}_img_{img_index+1}.png"
#             img_path = os.path.join(out_dir, img_name)

#             pix.save(img_path)
#             pix = None

#             image_paths.append(img_path)

#     doc.close()
#     return md_text, image_paths


# md_text, image_files = extract_pdf_text_and_images("Studio-cxn.pdf")

# print("✅ Markdown length:", len(md_text))
# print("✅ Total extracted images:", len(image_files))
# print("Sample image:", image_files[:2])



import os
import io
import json
import pickle
from dataclasses import dataclass
from typing import List, Optional

import fitz  # PyMuPDF
from pptx import Presentation

from google.cloud import vision

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings



import os
from dotenv import load_dotenv
load_dotenv()
# =========================
# CONFIG
# =========================
@dataclass
class BuildConfig:
    input_path: str
    out_dir: str = "rag_store"

    faiss_dir: str = "faiss_dense"
    bm25_file: str = "bm25.pkl"
    chunks_file: str = "chunks.json"

    # Gemini Embedding model
    embedding_model: str = "models/embedding-001"

    chunk_size: int = 1200
    chunk_overlap: int = 200

    # OCR images temp folder
    image_dir: str = "extracted_images"


# =========================
# OCR (Google Vision)
# =========================
class GoogleVisionOCR:
    def __init__(self):
        self.client = vision.ImageAnnotatorClient()

    def google_vision_ocr_bytes(self, image_bytes: bytes) -> str:
        image = vision.Image(content=image_bytes)
        response = self.client.text_detection(image=image)

        if response.error.message:
            raise Exception(f"Google Vision API Error: {response.error.message}")

        if response.text_annotations:
            return response.text_annotations[0].description.strip()

        return ""


# =========================
# TEXT CLEANER
# =========================
class TextCleaner:
    def clean(self, text: str) -> str:
        if not text:
            return ""
        text = text.replace("\x00", " ").replace("\t", " ")
        text = "\n".join([line.rstrip() for line in text.splitlines()])
        return text.strip()


# =========================
# PDF EXTRACTOR (TEXT + IMAGES + OCR)
# =========================
class PDFExtractor:
    def __init__(self, ocr: GoogleVisionOCR, cleaner: TextCleaner):
        self.ocr = ocr
        self.cleaner = cleaner

    def extract(self, pdf_path: str) -> str:
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        doc = fitz.open(pdf_path)

        final_blocks = []

        for page_index in range(len(doc)):
            page = doc[page_index]

            page_blocks = []

            # 1) Page text
            page_text = self.cleaner.clean(page.get_text("text"))
            if page_text:
                page_blocks.append(f"--- PAGE {page_index+1} TEXT ---\n{page_text}")

            # 2) Page images OCR
            images = page.get_images(full=True)
            for img_i, img in enumerate(images):
                xref = img[0]
                base_image = doc.extract_image(xref)
                image_bytes = base_image["image"]

                ocr_text = self.cleaner.clean(self.ocr.google_vision_ocr_bytes(image_bytes))
                if ocr_text:
                    page_blocks.append(
                        f"--- PAGE {page_index+1} IMAGE {img_i+1} OCR ---\n{ocr_text}"
                    )

            # Add this page content as one block
            if page_blocks:
                final_blocks.append("\n".join(page_blocks))

        doc.close()

        return self.cleaner.clean("\n\n".join(final_blocks))


# =========================
# PPT EXTRACTOR (TEXT + IMAGES + OCR)
# =========================
class PPTExtractor:
    def __init__(self, ocr: GoogleVisionOCR, cleaner: TextCleaner):
        self.ocr = ocr
        self.cleaner = cleaner

    def extract(self, ppt_path: str) -> str:
        if not os.path.exists(ppt_path):
            raise FileNotFoundError(f"PPT not found: {ppt_path}")

        prs = Presentation(ppt_path)

        final_blocks = []

        for slide_index, slide in enumerate(prs.slides, start=1):
            slide_blocks = []

            # 1) Slide normal text
            slide_text_parts = []
            for shape in slide.shapes:
                if hasattr(shape, "text") and shape.text:
                    slide_text_parts.append(shape.text.strip())

            slide_text = self.cleaner.clean("\n".join(slide_text_parts))
            if slide_text:
                slide_blocks.append(f"--- SLIDE {slide_index} TEXT ---\n{slide_text}")

            # 2) Slide images OCR
            for shape_index, shape in enumerate(slide.shapes, start=1):
                if shape.shape_type == 13:  # picture
                    try:
                        image_bytes = shape.image.blob
                        ocr_text = self.cleaner.clean(self.ocr.google_vision_ocr_bytes(image_bytes))

                        if ocr_text:
                            slide_blocks.append(
                                f"--- SLIDE {slide_index} IMAGE {shape_index} OCR ---\n{ocr_text}"
                            )
                    except Exception:
                        pass

            # Add this slide content as one block
            if slide_blocks:
                final_blocks.append("\n".join(slide_blocks))

        return self.cleaner.clean("\n\n".join(final_blocks))


# =========================
# ROUTER (PDF or PPT)
# =========================
class FileExtractorRouter:
    def __init__(self, pdf_extractor: PDFExtractor, ppt_extractor: PPTExtractor):
        self.pdf_extractor = pdf_extractor
        self.ppt_extractor = ppt_extractor

    def extract(self, file_path: str) -> str:
        ext = os.path.splitext(file_path)[1].lower()

        if ext == ".pdf":
            return self.pdf_extractor.extract(file_path)

        if ext in [".ppt", ".pptx"]:
            return self.ppt_extractor.extract(file_path)

        raise ValueError(f"Unsupported file type: {ext}")


# =========================
# CHUNKING
# =========================
class Chunker:
    def __init__(self, chunk_size: int, chunk_overlap: int):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n# ", "\n## ", "\n### ", "\n\n", "\n", ". ", " ", ""],
        )

    def split(self, text: str, source: str) -> List[Document]:
        docs = [Document(page_content=text, metadata={"source": source})]
        return self.splitter.split_documents(docs)


# =========================
# CHUNK STORE
# =========================
class ChunkStore:
    def save(self, chunks: List[Document], path: str):
        data = [{"page_content": c.page_content, "metadata": c.metadata} for c in chunks]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def load(self, path: str) -> List[Document]:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return [Document(page_content=x["page_content"], metadata=x["metadata"]) for x in data]


# =========================
# FAISS DENSE INDEX
# =========================
class DenseIndex:
    def __init__(self, embedding_model: str):
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model=embedding_model,
            google_api_key=os.getenv("GOOGLE_API_KEY"),
        )
        self.db: Optional[FAISS] = None

    def build(self, chunks: List[Document]) -> FAISS:
        self.db = FAISS.from_documents(chunks, self.embeddings)
        return self.db

    def save(self, path: str):
        if not self.db:
            raise ValueError("FAISS DB not built yet.")
        self.db.save_local(path)


# =========================
# BUILD PIPELINE
# =========================
class BuildPipeline:
    def __init__(self, cfg: BuildConfig):
        self.cfg = cfg

        self.cleaner = TextCleaner()
        self.ocr = GoogleVisionOCR()

        self.pdf_extractor = PDFExtractor(self.ocr, self.cleaner)
        self.ppt_extractor = PPTExtractor(self.ocr, self.cleaner)

        self.router = FileExtractorRouter(self.pdf_extractor, self.ppt_extractor)
        self.chunker = Chunker(cfg.chunk_size, cfg.chunk_overlap)
        self.chunk_store = ChunkStore()
        self.dense_index = DenseIndex(cfg.embedding_model)

    def run(self):
        os.makedirs(self.cfg.out_dir, exist_ok=True)

        faiss_path = os.path.join(self.cfg.out_dir, self.cfg.faiss_dir)
        bm25_path = os.path.join(self.cfg.out_dir, self.cfg.bm25_file)
        chunks_path = os.path.join(self.cfg.out_dir, self.cfg.chunks_file)

        print("✅ Step 1: Extract text + OCR from file...")
        full_text = self.router.extract(self.cfg.input_path)

        if not full_text.strip():
            raise ValueError("No text extracted (maybe scanned and OCR failed).")

        print("✅ Step 2: Chunking...")
        chunks = self.chunker.split(full_text, source=self.cfg.input_path)

        print(f"✅ Total chunks: {len(chunks)}")

        print("✅ Step 3: Save chunks.json...")
        self.chunk_store.save(chunks, chunks_path)

        print("✅ Step 4: Build FAISS dense index...")
        self.dense_index.build(chunks)

        print("✅ Step 5: Save FAISS index...")
        self.dense_index.save(faiss_path)

        print("✅ Step 6: Save BM25 chunks pickle...")
        with open(bm25_path, "wb") as f:
            pickle.dump(chunks, f)

        print("\n🎉 DONE!")
        print("Saved:")
        print(" - FAISS:", faiss_path)
        print(" - BM25 :", bm25_path)
        print(" - JSON :", chunks_path)


# =========================
# RUN
# =========================
if __name__ == "__main__":
    os.environ["GOOGLE_API_KEY"] = os.getenv("GEMINI_KEY")  # better: set env outside

    cfg = BuildConfig(
        input_path="pdf_data/Studio-cxn.pdf",  # or .pptx
        out_dir="studio1",
    )

    BuildPipeline(cfg).run()
