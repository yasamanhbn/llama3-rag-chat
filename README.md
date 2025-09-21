# Llama-3 RAG: Question Answering with Local Documents

This project is a **Retrieval-Augmented Generation (RAG)** pipeline built with:

* [Meta Llama-3-Instruct](https://huggingface.co/meta-llama) (via Hugging Face `transformers`)
* [ChromaDB](https://www.trychroma.com/) for vector storage & retrieval
* [sentence-transformers](https://www.sbert.net/) for local embeddings

It lets you **index your own text files** and then ask natural-language questions. Relevant chunks are retrieved and passed into Llama-3 to generate concise answers.

Base RAG code and data inspired by [pdichone/rag-intro-chat-with-docs](https://github.com/pdichone/rag-intro-chat-with-docs)

---

## 📦 Installation

Clone this repo:

```bash
git clone https://github.com/yasamanhbn/llama3-rag-chat.git
cd llama3-rag-chat
```

Install dependencies:

```bash
pip install -U transformers accelerate bitsandbytes sentence-transformers chromadb python-dotenv
```

---

## ⚙️ Setup

### 1. Hugging Face Login

Meta requires you to accept the Llama-3 license. Do this once:

```bash
huggingface-cli login
```

* Visit [Meta Llama models on Hugging Face](https://huggingface.co/meta-llama)
* Accept license terms for `Meta-Llama-3-8B-Instruct` (or other versions)

### 2. Data

Put your `.txt` documents inside a folder (default: `./news_articles`).
Example structure:

```
news_articles/
 ├─ doc1.txt
 ├─ doc2.txt
 └─ ...
```

---

## ▶️ Usage

Index documents and run a sample query:

```bash
python RAG.py
```
