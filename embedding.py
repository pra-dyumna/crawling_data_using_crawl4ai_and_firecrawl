# from qdrant_client import models, QdrantClient
# from sentence_transformers import SentenceTransformer
# import json
# encoder = SentenceTransformer("all-MiniLM-L6-v2")

# client = QdrantClient(":memory:")

# with open("cleaned_crawl1.json", "r", encoding="utf-8") as f:
#     raw_data = json.load(f)
# client.create_collection(
#     collection_name="webdata",
#     vectors_config=models.VectorParams(
#         size=encoder.get_sentence_embedding_dimension(),  # Vector size is defined by used model
#         distance=models.Distance.COSINE,
#     ),
# )
# client.upload_points(
#     collection_name="webdata",
#     points=[
#         models.PointStruct(
#             id=idx, vector=encoder.encode(doc["description"]).tolist(), payload=doc
#         )
#         for idx, doc in enumerate(raw_data)
#     ],
# )

# hits = client.query_points(
#     collection_name="webdata",
#     query=encoder.encode("who is the ceo of kraftors").tolist(),
#     limit=3,
# ).points

# for hit in hits:
#     print(hit.payload, "score:", hit.score)




import json
import re
from qdrant_client import QdrantClient
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Qdrant
# from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
 
from langchain_text_splitters import RecursiveCharacterTextSplitter

from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance
from langchain_community.embeddings import HuggingFaceEmbeddings

from langchain_community.vectorstores import FAISS
from langchain_qdrant import Qdrant


def clean_text(text: str) -> str:
    text = re.sub(r'\s+', ' ', text)          # normalize spaces
    text = re.sub(r'{{.*?}}', '', text)       # remove template vars
    text = re.sub(r'Recaptcha.*', '', text, flags=re.I)
    text = re.sub(r'I am not a robot.*', '', text, flags=re.I)
    return text.strip()


with open("cleaned_crawl1.json", "r", encoding="utf-8") as f:
    raw_data = json.load(f)

# text_splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=0)
# texts = text_splitter.split_text(document)


text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100,
)


documents = []

for item in raw_data:
    content = item.get("content")
    url = item.get("url")

    if not content:
        continue

    content = clean_text(content)

    # Small content → single chunk
    if len(content) < 500:
        documents.append(
            Document(
                page_content=content,
                metadata={"url": url}
            )
        )
    else:
        chunks = text_splitter.split_text(content)
        for idx, chunk in enumerate(chunks):
            documents.append(
                Document(
                    page_content=chunk,
                    metadata={
                        "url": url,
                        "chunk_id": idx
                    }
                )
            )

print(documents[0])


embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-base-en-v1.5"
)

# embeddings = HuggingFaceInferenceAPIEmbeddings(

#     model_name="BAAI/bge-base-en-v1.5"
# )


# embeddings = HuggingFaceInferenceAPIEmbeddings(

#     model_name="BAAI/bge-base-en-v1.5"
# )

vector_store = FAISS.from_documents(
    documents=documents,
    embedding=embeddings
)


# # Persistent Qdrant
# client = QdrantClient(path="./qdrant_data")
# vector_size = len(embeddings.embed_query("test"))
# # Create collection (only once)
# client.create_collection(
#     collection_name="chatdata",
#     vectors_config=VectorParams(
#         size=vector_size,
#         distance=Distance.COSINE,
#     ),
# )

# # Attach LangChain
# vector_store = Qdrant(
#     client=client,
#     collection_name="chatdata",
#     embeddings=embeddings,
# )

# print("✅ Qdrant + LangChain connected correctly")


# question = "what is the product of kraftors"
# docs = vector_store.similarity_search(question, k=4)
# for doc in docs:
#     print(doc.page_content)


vector_store.save_local("./faiss_store1")
print("✅ FAISS vector store saved")