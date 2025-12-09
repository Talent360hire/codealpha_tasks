from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import tempfile
import os
import traceback

import pdfplumber
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
import ollama

# ------------------------------------------------------
# Initialize FastAPI app
# ------------------------------------------------------
app = FastAPI(title="OpenAIHub - RAG Assistant", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ------------------------------------------------------
# Initialize Embeddings and Chroma
# ------------------------------------------------------
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
embed_model = SentenceTransformer(EMBED_MODEL_NAME)

CHROMA_DIR = "./chroma_db"
client = chromadb.Client(Settings(chroma_db_impl="duckdb+parquet", persist_directory=CHROMA_DIR))

COLLECTION_NAME = "openaihub_docs"
if COLLECTION_NAME in [c.name for c in client.list_collections()]:
    collection = client.get_collection(name=COLLECTION_NAME)
else:
    collection = client.create_collection(name=COLLECTION_NAME)


# ------------------------------------------------------
# Helper functions
# ------------------------------------------------------
def extract_text_from_pdf_bytes(pdf_bytes: bytes) -> str:
    """Extract text from PDF bytes using pdfplumber."""
    tmpf = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    try:
        tmpf.write(pdf_bytes)
        tmpf.flush()
        tmpf.close()
        text_parts = []
        with pdfplumber.open(tmpf.name) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)
    finally:
        try:
            os.unlink(tmpf.name)
        except Exception:
            pass
    return "\n\n".join(text_parts)


def chunk_text(text: str, max_tokens=500, overlap=50):
    """Split text into overlapping chunks."""
    if not text:
        return []
    max_chars = max_tokens * 4
    overlap_chars = overlap * 4
    chunks = []
    start = 0
    L = len(text)
    while start < L:
        end = start + max_chars
        if end >= L:
            chunks.append(text[start:L].strip())
            break
        slice_text = text[start:end]
        nl = slice_text.rfind("\n")
        if nl > int(max_chars * 0.4):
            split_at = start + nl
        else:
            sp = slice_text.rfind(" ")
            split_at = start + sp if sp > 0 else end
        chunk = text[start:split_at].strip()
        if chunk:
            chunks.append(chunk)
        start = split_at - overlap_chars
        if start < 0:
            start = 0
        if len(chunks) > 1000:
            break
    return chunks


# ------------------------------------------------------
# API Models
# ------------------------------------------------------
class ChatRequest(BaseModel):
    message: str


# ------------------------------------------------------
# Routes
# ------------------------------------------------------
@app.get("/")
def home():
    return {"message": "✅ OpenAIHub RAG Assistant backend is running."}


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    """Upload and index a PDF or TXT file."""
    try:
        contents = await file.read()
        filename = file.filename.lower()

        # Extract text
        if filename.endswith(".pdf"):
            text = extract_text_from_pdf_bytes(contents)
        else:
            try:
                text = contents.decode("utf-8")
            except Exception:
                text = contents.decode("latin-1", errors="ignore")

        if not text or len(text.strip()) == 0:
            return {"error": "No readable text extracted from file."}

        # Chunking
        chunks = chunk_text(text, max_tokens=500, overlap=50)
        if len(chunks) == 0:
            return {"error": "Failed to split document into chunks."}

        # Embedding
        embeddings = embed_model.encode(chunks, show_progress_bar=False, convert_to_numpy=True).tolist()

        # Prepare metadata
        ids = [f"{file.filename}__{i}" for i in range(len(chunks))]
        metadatas = [
            {
                "source": file.filename,
                "chunk_index": i,
                "text_preview": (chunks[i][:200] + "...") if len(chunks[i]) > 200 else chunks[i],
            }
            for i in range(len(chunks))
        ]

        # Store in Chroma
        collection.add(ids=ids, documents=chunks, metadatas=metadatas, embeddings=embeddings)
        client.persist()

        return {"filename": file.filename, "chunks_added": len(chunks)}

    except Exception as e:
        traceback.print_exc()
        return {"error": str(e)}


@app.post("/chat")
async def chat(req: ChatRequest):
    """Chat using Retrieval-Augmented Generation (RAG)."""
    try:
        query = req.message.strip()
        if not query:
            return {"error": "Empty query."}

        # Encode query and retrieve relevant chunks
        q_emb = embed_model.encode([query], show_progress_bar=False, convert_to_numpy=True).tolist()[0]
        results = collection.query(
            query_embeddings=[q_emb],
            n_results=4,
            include=["documents", "metadatas", "distances", "ids"],
        )

        docs = []
        for docs_list in results["documents"]:
            for d in docs_list:
                docs.append(d)

        context = "\n\n---\n\n".join(docs) if docs else ""
        system_prompt = (
            "You are an assistant that answers questions using ONLY the provided context. "
            "If the answer is not in the context, say you don't have enough information."
        )
        user_prompt = f"CONTEXT:\n{context}\n\nQUESTION: {query}\n\nAnswer concisely."

        try:
            response = ollama.chat(
                model="mistral",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                stream=False,
            )
            message = response.get("message", {}).get("content", "")
            return {"response": message, "retrieved_docs": len(docs)}

        except Exception as e:
            return {"response": f"(LLM error) {e}\n\nContext preview:\n{context[:1200]}", "retrieved_docs": len(docs)}

    except Exception as e:
        traceback.print_exc()
        return {"error": str(e)}
    