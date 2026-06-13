# 🏛️ Ancient Egypt RAG Chatbot & Evaluation Pipeline

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-Local_LLM-orange?style=for-the-badge)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_Store-FF6B6B?style=for-the-badge)

A production-ready Retrieval-Augmented Generation (RAG) chatbot designed to answer questions about Ancient Egypt. It uses Margaret Bunson's *Encyclopedia of Ancient Egypt* as its knowledge base, keeping your data entirely local by leveraging **Ollama** for language modeling and **ChromaDB** for vector storage.

What makes this project special? It comes fully equipped with a **RAGAS-style evaluation pipeline** to automatically measure the quality of the chatbot's answers!

## ✨ Features

- **100% Local & Private:** No API keys required. All embeddings and LLM inferences run locally on your machine.
- **RAG Architecture:** Intelligently retrieves relevant context from the encyclopedia to ground the LLM's answers and reduce hallucinations.
- **Built-in RAG Evaluation:** Quantify your chatbot's performance using endpoints that calculate *Faithfulness, Answer Relevancy, Context Precision,* and *Context Recall*.
- **Model Switching:** Easily switch between different local models (e.g., Llama 3, Mistral, Gemma) via the UI or API.
- **FastAPI Backend:** High-performance asynchronous API with interactive Swagger documentation.

---

## 🗂️ Project Structure

```text
rag_project/
├── backend/
│   ├── main.py          # FastAPI application (RAG pipeline + endpoints)
│   └── evaluator.py     # RAGAS-style evaluation logic
├── frontend/
│   └── index.html       # Web-based Chat UI
├── pdf/
│   └── encyclopedia.pdf # The knowledge base document
├── chroma_db/           # Local vector database (auto-generated on first run)
└── requirements.txt     # Python dependencies
```

---

## 🚀 Getting Started

### 1. Prerequisites

- **Python 3.10+** installed on your system.
- **Ollama** installed and running. Get it from [ollama.com](https://ollama.com/).

### 2. Prepare the LLM

Pull the default Llama 3.1 model (or any other model you prefer) via Ollama in your terminal:

```bash
ollama pull llama3.1:8b
```

### 3. Clone and Setup

Clone the repository and navigate to the project directory:

```bash
git clone https://github.com/yourusername/ancient-egypt-rag.git
cd ancient-egypt-rag/rag_project
```

Create and activate a virtual environment (Recommended):

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

Install the required Python dependencies:

```bash
pip install -r requirements.txt
```

### 4. Add the Knowledge Base

Ensure your source PDF is placed in the correct directory:
`pdf/encyclopedia.pdf`

### 5. Run the Server

Navigate to the backend directory and start the FastAPI server:

```bash
cd backend
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

> **Note:** The **first run** will take 1–3 minutes as it needs to parse the PDF, generate embeddings, and build the ChromaDB vector store. Subsequent runs will load instantly from the cached database.

### 6. Start Chatting!

Open your web browser and navigate to:
**[http://localhost:8000](http://localhost:8000)**

---

## 🔌 Core API Endpoints

The FastAPI backend provides several endpoints. View the full interactive API documentation at `http://localhost:8000/docs`.

| Method | Endpoint   | Description                              |
|--------|------------|------------------------------------------|
| `GET`  | `/health`  | Check system status & document chunk count |
| `GET`  | `/models`  | List all available models downloaded in Ollama |
| `POST` | `/ask`     | Submit a question to the RAG pipeline    |

---

## 📊 RAG Evaluation (RAGAS-style)

This project includes endpoints specifically designed to test the quality of your RAG pipeline. Instead of guessing if your chatbot is doing a good job, you can programmatically evaluate its answers!

We measure 4 core metrics:
1. **Faithfulness**: Is the answer derived *only* from the retrieved context (no hallucinations)?
2. **Answer Relevancy**: Does the answer actually address the user's question?
3. **Context Precision**: Are the most relevant chunks of text retrieved first?
4. **Context Recall**: Did the retrieval system fetch all the necessary information to answer the question?

### Evaluation Endpoints

| Method | Endpoint           | Description                                  |
|--------|--------------------|----------------------------------------------|
| `POST` | `/evaluate`        | Evaluate a single Q&A pair with all 4 metrics|
| `POST` | `/evaluate/batch`  | Evaluate multiple samples & get aggregate scores |

### Example POST `/evaluate` Payload

```json
{
  "question": "Who was Ramesses II?",
  "answer": "Ramesses II was a pharaoh of the 19th Dynasty...",
  "contexts": [
    "Ramesses II (the Great) was the third pharaoh of the Nineteenth Dynasty..."
  ],
  "ground_truth": "He was a powerful pharaoh of the 19th Dynasty.",
  "model": "llama3.1:8b"
}
```

---

## ⚡ Configuration

You can tweak the RAG parameters by modifying the constants at the top of `backend/main.py`:

| Variable          | Default                | Description                                      |
|-------------------|------------------------|--------------------------------------------------|
| `CHUNK_SIZE`      | `400` words            | Size of each text chunk from the PDF             |
| `CHUNK_OVERLAP`   | `50` words             | Word overlap between adjacent chunks             |
| `TOP_K`           | `4`                    | Number of relevant chunks retrieved per query    |
| `EMBED_MODEL`     | `all-MiniLM-L6-v2`     | The Sentence Transformer model used for encoding |

---

## 🤝 Contributing

Contributions are welcome! If you'd like to improve the UI, add new evaluation metrics, or optimize the retrieval logic, feel free to open a Pull Request.

## 📝 License

Distributed under the MIT License. See `LICENSE` for more information.
