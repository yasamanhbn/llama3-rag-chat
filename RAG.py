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