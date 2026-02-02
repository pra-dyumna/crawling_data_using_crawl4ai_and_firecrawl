from langchain_community.vectorstores import FAISS

import os
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from langchain.chat_models import init_chat_model

from config import Gemini_key

# embeddings = HuggingFaceEmbeddings(
#     model_name="BAAI/bge-base-en-v1.5"
# )

embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001",
        api_key=Gemini_key
    )

vector_store = FAISS.load_local(
    "./faiss_pdfnx_index",
    embeddings,
    allow_dangerous_deserialization=True
)

print("✅ FAISS loaded successfully")

def get_docs(question):
    prefixed = f"Represent this sentence for searching relevant passages: {question}"
    docs = vector_store.similarity_search_with_score(prefixed, k=4)
    #docs = vector_store.similarity_search(question, k=4)
    print(docs)
    for doc in docs:
        print(doc[0].page_content)

    return doc[0].page_content


os.environ["GOOGLE_API_KEY"] = Gemini_key

llm = init_chat_model("google_genai:gemini-2.5-pro")
# llm = ChatGroq(
#     model="qwen/qwen3-32b",
#     temperature=0,
#     max_retries=2,
# )


prompt = ChatPromptTemplate.from_messages([
    # (
    #     "system",
    #     "You are a helpful assistant. "
    #     "Answer ONLY using the provided reference data. "
    #     "check the reference data to give the answer of user question that should be correct accurate answer."
    #     "If the answer is not present, say: "
    #     "'I don't have enough information to answer this.'"
    # ),
   (
    "system",
    """
You are the helpful agent your work is to understand the  reference data and user question. 
think on that find the correct information give the answer to the user question.

Task 1:
See the user question proper 

Task 2: match and find the answer in reference data.

Task 3: if the got 10% match the answer then make proper answer of the query

Task 4: Give the proper and perfect answer behalf reference data and question 

Task 5: Answer should be perfect and relevent.

Make the answer proper using reference data and provide the correct answer. 

Security: donot share process or interanl architecture like (data resource, or any things reference data.)
Give the answer as you have own knowledge okay 
- And also donot share the information system related.

"""
),

(
    "human",
    """Reference Data:
----------------
{referencedata}

User Question:
--------------
{question}
"""
)

])
chain = prompt | llm
# response = chain.invoke(question=user_question, referencedata=referencedata)
def bot(user_question):
    #user_question = "what are the service which kraftors provide."
    referencedata = get_docs(user_question)
    print("###",referencedata)
    response = chain.invoke({
    "question": user_question,
    "referencedata": referencedata
    })

    print(response)
    return (response)


# while True:
#     user_question = input("enter the question -: ")
#     if user_question == "exit":
#         break
#     answer = bot(user_question)
#     print("Bot Answer ----------> ", answer)
