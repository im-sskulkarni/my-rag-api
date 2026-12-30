import chromadb
from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
from PyPDF2 import PdfReader
from io import BytesIO
from google import genai
import os

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=GEMINI_API_KEY)
MODEL = "gemini-3.5-flash-lite"
EMBED_MODEL = "gemini-embedding-001"

app = FastAPI(title="Ask My Docs API")
chroma = chromadb.PersistentClient(path="./db")
collection = chroma.get_or_create_collection(name="docs")

def embed(texts):
    res = client.models.embed_content(model=EMBED_MODEL, contents=texts)
    return [e.values for e in res.embeddings]

@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    reader = PdfReader(BytesIO(await file.read()))
    text = "\n".join([p.extract_text() or "" for p in reader.pages])
    chunks = [text[i:i+1500] for i in range(0, len(text), 1200)]
    ids = [f"chunk_{i}" for i in range(len(chunks))]
    collection.upsert(ids=ids, documents=chunks, embeddings=embed(chunks))
    return {"message": f"Uploaded {len(chunks)} chunks from {file.filename}"}

class AskRequest(BaseModel):
    question: str

@app.post("/ask")
async def ask(req: AskRequest):
    q_emb = embed([req.question])[0]
    results = collection.query(query_embeddings=[q_emb], n_results=8)
    context = "\n---\n".join(results["documents"][0])
    prompt = f"""You are a helpful assistant answering questions about a document.
Use the context below to answer. 
- If context has relevant info, answer in a friendly, complete way, even if you need to summarize across chunks.
- If context is partial, say what you found and note what's missing.
- Only say "I don't know" if context is completely unrelated to the question.

Context:
{context}

Question: {req.question}"""
    res = client.models.generate_content(model=MODEL, contents=prompt)
    return {"answer": res.text, "sources": results["documents"][0]}

@app.get("/")
def health():
    return {"status": "RAG API running"}
