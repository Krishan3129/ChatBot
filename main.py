from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from openai import AzureOpenAI
from langchain_openai import AzureOpenAIEmbeddings
import faiss
import numpy as np
import json
import os

# Chat model configuration
AZURE_CHAT_ENDPOINT = "*********************"
AZURE_CHAT_API_KEY = "**************"
AZURE_CHAT_DEPLOYMENT = "gpt-4.1"

# Embedding model configuration
AZURE_EMBEDDING_ENDPOINT = "**********************"
AZURE_EMBEDDING_API_KEY = "**************************"
AZURE_EMBEDDING_DEPLOYMENT = "Rulebot_Test"

AZURE_API_VERSION = "2024-02-01"


# Chat client (for generation)
chat_client = AzureOpenAI(
    azure_endpoint=AZURE_CHAT_ENDPOINT,
    api_key=AZURE_CHAT_API_KEY,
    api_version="2024-12-01-preview"
)

# Embedding client (for vector creation)
embedding_client = AzureOpenAIEmbeddings(
    api_key=AZURE_EMBEDDING_API_KEY,
    azure_endpoint=AZURE_EMBEDDING_ENDPOINT,
    azure_deployment=AZURE_EMBEDDING_DEPLOYMENT,
    api_version=AZURE_API_VERSION
)

# FastAPI setup

app = FastAPI(title="RAG Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:4200"],
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)

# Build vector DBs

VECTOR_DBS = {}

def build_vector_db(client_id, json_path):
    """Load JSON rules and build FAISS index with searchable condition values."""
    if not os.path.exists(json_path):
        print(f" File not found for {client_id}: {json_path}")
        return

    with open(json_path, "r", encoding="utf-8") as f:
        docs = json.load(f)

    texts = []
    for d in docs:
        cond = d.get("conditions", {})
        # Flatten all condition keys and values so they are searchable
        cond_text = " ".join(f"{k} {v}" for k, v in cond.items())

        text_parts = [
            cond_text,
            d.get("rule_name", ""),
            d.get("description", ""),
            d.get("expected_behavior", ""),
            d.get("failure_message", "")
        ]
        combined_text = " | ".join([t for t in text_parts if t])
        texts.append(combined_text)

    embeddings = embedding_client.embed_documents(texts)
    embeddings = np.array(embeddings, dtype="float32")

    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)
    VECTOR_DBS[client_id] = (index, texts)
    print(f" Loaded {len(texts)} rules for client {client_id}")


build_vector_db("AUNC", "data/AUNC_docs.json")
build_vector_db("CUP", "data/CUP_docs.json")


# RAG logic

import re

def preprocess_query(query: str):
    """Normalize and expand query with related keywords for better semantic matching."""
    q = query.lower()
    # Add synonyms or related terms to improve embedding context
    if re.search(r"\bmodifier\b|\bmod\b", q):
        q += " billing modifier mod"
    if re.search(r"\bcpt\b|\bcode\b", q):
        q += " cpt code procedure"
    if re.search(r"\bdx\b|\bdiagnosis\b", q):
        q += " diagnosis dx icd code"
    if re.search(r"\bpayer\b|\binsurance\b", q):
        q += " payer insurance"
    if re.search(r"\bunit\b|\bbilling\b", q):
        q += " billing unit quantity"
    return q


def retrieve_context(client_id, query, top_k=5):
    """Retrieve top documents using semantic similarity and light keyword filtering."""
    if client_id not in VECTOR_DBS:
        return "No documents found for this client."

    index, texts = VECTOR_DBS[client_id]
    expanded_query = preprocess_query(query)

    # --- Semantic search using embeddings ---
    query_emb = np.array(embedding_client.embed_query(expanded_query), dtype="float32").reshape(1, -1)
    distances, indices = index.search(query_emb, top_k)

    # Get top matches by semantic similarity
    semantic_matches = [texts[i] for i in indices[0]]

    # --- Lightweight keyword boost ---
    keyword_matches = []
    for t in texts:
        if any(term in t.lower() for term in query.lower().split()):
            keyword_matches.append(t)

    # Combine and deduplicate
    combined = list(dict.fromkeys(semantic_matches + keyword_matches))
    return "\n".join(combined[:top_k])


def run_query(client_id: str, message: str):
    context = retrieve_context(client_id, message)
    if not context.strip():
        return "Unable to find information about that in the current rule set."

    prompt = f"""
You are a billing rule assistant for client {client_id}.
Use ONLY the information provided in the context below to answer.
If multiple rules are relevant, list each rule on a new line and separate them with a blank line.
Format the reply clearly with bullet points and small gaps between sections.

For each rule, show:
• Rule name:
    <rule name text>

• Expected behavior:
    <expected behavior text>

• Failure message:
    <failure message text>
   
If no relevant rule is found, reply exactly:
"Unable to find information about that in the current rule set."

Context:
{context}

Question:
{message}
"""

    response = chat_client.chat.completions.create(
        model=AZURE_CHAT_DEPLOYMENT,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a strict rule assistant. "
                    "Never use outside knowledge; only restate what appears in the context. "
                    "When listing multiple rules, leave one blank line between them."
                ),
            },
            {"role": "user", "content": prompt.strip()},
        ],
    )
    return response.choices[0].message.content

# =========================================================
# API endpoints
# =========================================================
@app.get("/api/ping")
async def ping():
    """Check connectivity to Azure OpenAI."""
    try:
        response = chat_client.models.list()
        model_names = [m.id for m in response.data] if hasattr(response, "data") else []
        return {"status": "ok", "message": "Connected to Azure OpenAI", "models": model_names[:3]}
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.post("/api/chat")
async def chat_endpoint(request: Request):
    try:
        body = await request.json()
        client_id = body.get("client_id")
        message = body.get("message")

        if not client_id or not message:
            return {"error": "client_id and message are required"}

        reply = run_query(client_id, message)
        return {"reply": reply}
    except Exception as e:
        import traceback
        print("Backend error:", traceback.format_exc())
        return {"error": f"Backend exception: {e}"}


# Run the app

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
