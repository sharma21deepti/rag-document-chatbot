import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from google import genai

def ingest_document(file_path):
    print("Loading PDF...")
    loader = PyPDFLoader(file_path)
    documents = loader.load()

    print("Splitting text ...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size = 500,
        chunk_overlap = 50
    )
    chunks = splitter.split_documents(documents)
    print("Creating Embeddings...")
    client = genai.Client()
    # result = client.models.embed_content(
    #     model="gemini-embedding-2",
    #     contents="What is the meaning of life?"
    # )
    embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
    )
    print("Number of documents:--------", len(documents))
    print("Number of chunks:-----------", len(chunks))
    print("Storing in vector database...")
    db = Chroma.from_documents(
        chunks,embeddings,persist_directory = "vector_db"
    )
    db.persist()
    print("ingestion complete")
