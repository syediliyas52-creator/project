# Agriculture RAG Chatbot

This project builds a command-line agriculture chatbot using a RAG pipeline:

```text
PDF/TXT Agricultural Data
        ↓
Document Loader
        ↓
Text Splitter
        ↓
Embeddings
        ↓
FAISS Vector Store
        ↓
Retriever
        ↓
Prompt + Gemini LLM
        ↓
Final Answer
```

## Tech Stack

| Component | Choice | Reason |
| --- | --- | --- |
| LLM | Gemini 2.5 Flash Lite | Fast, low-cost, strong for chatbot answers |
| Embeddings | `BAAI/bge-small-en-v1.5` | Lightweight, accurate semantic retrieval, CPU-friendly |
| Vector DB | FAISS | Local, fast, free |
| Framework | LangChain LCEL | Modern and composable RAG architecture |
| Retriever | FAISS similarity retriever | Production-standard semantic search |
| Loaders | `PyPDFLoader`, `TextLoader` | Supports PDF and TXT agricultural documents |

## Project Structure

```text
agriculture_rag/
├── data/
│   ├── agriculture.txt
│   └── farming.txt
├── app.py
├── requirements.txt
├── .env.example
└── README.md
```

## Setup

Create and activate a virtual environment:

```powershell
python -m venv myenv
myenv\Scripts\activate
```

Install requirements:

```powershell
pip install -r requirements.txt
```

Create a `.env` file:

```powershell
Copy-Item .env.example .env
```

Edit `.env` and add your Gemini API key:

```text
GOOGLE_API_KEY=your_gemini_api_key_here
```

Run the chatbot:

```powershell
python app.py
```

Run the Streamlit app:

```powershell
streamlit run streamlit_app.py
```

## Add Your Own Data

Place `.txt` or `.pdf` agriculture documents inside the `data/` folder. The app loads all supported files automatically.

## How It Works

1. `TextLoader` and `PyPDFLoader` load agriculture documents.
2. `RecursiveCharacterTextSplitter` splits large documents into chunks.
3. `BAAI/bge-small-en-v1.5` converts chunks into embeddings.
4. FAISS stores embeddings locally and performs similarity search.
5. The retriever selects the top 4 relevant chunks.
6. Gemini receives the retrieved context and user question.
7. The chatbot answers only from the provided document context.

## Important Security Note

Do not hardcode API keys in `app.py`. Keep keys in `.env`, and do not commit `.env` to Git.
