# import pymupdf4llm
# from langchain_community.embeddings import HuggingFaceEmbeddings

# from langchain_community.vectorstores import FAISS
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# import pymupdf4llm
# from langchain_community.embeddings import HuggingFaceEmbeddings
# from langchain_community.vectorstores import FAISS
# from langchain_text_splitters import RecursiveCharacterTextSplitter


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




def create_faiss_index(documents):
    """Create FAISS vector store"""

    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-base-en-v1.5"
    )

    vector_store = FAISS.from_documents(
        documents=documents,
        embedding=embeddings
    )

    # Save locally
    vector_store.save_local("faiss_ppt_index")
    print("✅ FAISS index saved")

    return vector_store

import pymupdf4llm
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_community.document_loaders import UnstructuredPowerPointLoader
def ppt_to_content(ppt_file):
    loader = UnstructuredPowerPointLoader("Prototyping presentation.pptx")

    data = loader.load()
    data = data[0].page_content
    # print(data)
    return data





def split_ppt(data):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=80,
        separators=["\n\n", "## ", "### ", "\n", ". "]
    )
    docs = splitter.create_documents([data])
    return docs

data1  = ppt_to_content("Prototyping presentation.pptx")
data = split_ppt(data1)
print(data[0])

response = create_faiss_index(data)

# docs = load_pdf_for_rag("Jnana-Yoga-by-Swami-Vivekananda.pdf")

# faiss_db = create_faiss_index(docs)

