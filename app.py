import os
from fastapi import FastAPI,UploadFile,File
from dotenv import load_dotenv
from ingest import ingest_document
from query import ask_question

load_dotenv()
app = FastAPI()
@app.get("/") # this is a decorator
def home():
    return {
        "message":"Rag API is running"
    }

@app.post("/upload") #
async def upload_file(file: UploadFile = File(...)):
    file_location = f"uploads/{file.filename}"
    with open(file_location,"wb") as f:
        f.write(await file.read())
    ingest_document(file_location)
    return {
        "message": "Document uploaded and processed"
    }

@app.post("/ask")
def ask(question:str):
    answer = ask_question(question)
    return {
        "answer":answer
    }