import os
import chromadb
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch

CHROMA_PERSIST_PATH = "chroma_persistent_storage"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
LLAMA_MODEL_ID = "meta-llama/Meta-Llama-3-8B-Instruct"

# ------------------------
# Embedding model
# ------------------------
print("Loading embedding model:", EMBEDDING_MODEL_NAME)
embed_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

# ------------------------
# Chroma setup
# ------------------------
print("Starting Chroma at:", CHROMA_PERSIST_PATH)
chroma_client = chromadb.PersistentClient(path=CHROMA_PERSIST_PATH)
collection = chroma_client.get_or_create_collection(name="document_qa_collection")

# ------------------------
# Llama-3 model (HF Transformers)
# ------------------------
print("Loading Llama-3 model...")
tokenizer = AutoTokenizer.from_pretrained(LLAMA_MODEL_ID)

model = AutoModelForCausalLM.from_pretrained(
    LLAMA_MODEL_ID,
    device_map="auto",           
    torch_dtype=torch.float16,   # half precision (saves memory)
    load_in_4bit=True,           # requires bitsandbytes, reduces VRAM
)

generator = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    device_map="auto",
)

# ------------------------
# Helpers
# ------------------------
def load_documents_from_directory(directory_path):
    docs = []
    for filename in os.listdir(directory_path):
        if filename.endswith(".txt"):
            with open(os.path.join(directory_path, filename), "r", encoding="utf-8") as f:
                docs.append({"id": filename, "text": f.read()})
    return docs

def split_text(text, chunk_size=1000, overlap=20):
    chunks, start = [], 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        start = end - overlap
    return chunks

def get_embedding(text):
    return embed_model.encode(text, convert_to_numpy=True).tolist()

def index_directory(directory_path):
    docs = load_documents_from_directory(directory_path)
    chunked = []
    for doc in docs:
        chunks = split_text(doc["text"])
        for i, chunk in enumerate(chunks):
            chunked.append({"id": f"{doc['id']}_chunk{i+1}", "text": chunk})

    for c in chunked:
        emb = get_embedding(c["text"])
        collection.upsert(ids=[c["id"]], documents=[c["text"]], embeddings=[emb])

    print(f"Indexed {len(chunked)} chunks from {len(docs)} documents.")

def query_documents(question, n_results=3):
    q_emb = get_embedding(question)
    results = collection.query(query_embeddings=[q_emb], n_results=n_results, include=["documents"])
    return results["documents"][0] if "documents" in results else []

def generate_response(question, relevant_chunks, max_new_tokens=200):
    context = "\n\n".join(relevant_chunks)
    prompt = (
        "You are an assistant for question-answering tasks. Use the following context to answer the question. "
        "If you don't know, say so. Be concise (≤3 sentences).\n\n"
        f"Context:\n{context}\n\nQuestion:\n{question}\nAnswer:"
    )

    out = generator(prompt, max_new_tokens=max_new_tokens, temperature=0.2, do_sample=True)
    return out[0]["generated_text"][len(prompt):].strip()

if __name__ == "__main__":
    directory_path = "./news_articles"  # folder with .txt docs
    index_directory(directory_path)

    q = "Tell me about Databricks"
    chunks = query_documents(q)
    answer = generate_response(q, chunks)

    print("\n=== ANSWER ===")
    print(answer)