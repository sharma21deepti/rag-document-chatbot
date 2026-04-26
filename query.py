from langchain_community.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_google_genai import (ChatGoogleGenerativeAI,GoogleGenerativeAIEmbeddings)
from google import genai

def ask_question(question):
    print("Loading vector db")
    client = genai.Client()
    # result = client.models.embed_content(
    #     model="gemini-embedding-2",
    #     contents="What is the meaning of life?"
    # )
    embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
    )
    db = Chroma(
        persist_directory = "vector_db",
        embedding_function = embeddings
    )
    print("Searching similar chunks")
    results = db.similarity_search(
        question,
        k=3
    )

    print("Generating answer")
    llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0
    )
    context = ""
    for doc in results:
        context += doc.page_content

    response = llm.invoke(
        f"""
        Answer the question using the context below.
        Context:{context}
        Question:{question}
        """
    )
    return response.content