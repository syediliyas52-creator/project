import hashlib
import math
import os
from pathlib import Path
import sys

try:
    from dotenv import load_dotenv
    from langchain_community.document_loaders import PyPDFLoader, TextLoader
    from langchain_community.vectorstores import FAISS
    from langchain_core.embeddings import Embeddings
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.runnables import RunnablePassthrough
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ModuleNotFoundError as error:
    package_names = {
        "dotenv": "python-dotenv",
        "langchain_huggingface": "langchain-huggingface",
        "langchain_google_genai": "langchain-google-genai",
        "langchain_community": "langchain-community",
        "langchain_core": "langchain-core",
        "langchain_text_splitters": "langchain-text-splitters",
    }
    missing_package = package_names.get(error.name, error.name.replace("_", "-"))
    print(f"Missing Python package: {missing_package}")
    print("Install the project dependencies with:")
    print("  myenv\\Scripts\\activate")
    print("  pip install -r requirements.txt")
    sys.exit(1)


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ENV_FILE = BASE_DIR / ".env"
SUPPORTED_EXTENSIONS = {".pdf", ".txt"}
TRUE_VALUES = {"1", "true", "yes", "y"}


class LocalHashEmbeddings(Embeddings):
    """Small offline fallback for demos when Hugging Face model download is blocked."""

    def __init__(self, dimension: int = 384):
        self.dimension = dimension

    def _embed(self, text: str):
        vector = [0.0] * self.dimension

        for word in text.lower().split():
            digest = hashlib.sha256(word.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimension
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign

        norm = math.sqrt(sum(value * value for value in vector))
        if norm:
            vector = [value / norm for value in vector]

        return vector

    def embed_documents(self, texts):
        return [self._embed(text) for text in texts]

    def embed_query(self, text):
        return self._embed(text)


def load_documents(data_dir: Path):
    documents = []

    if not data_dir.exists():
        raise FileNotFoundError("The data folder does not exist. Create data/ and add files.")

    for file_path in sorted(data_dir.iterdir()):
        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        if file_path.suffix.lower() == ".pdf":
            loader = PyPDFLoader(str(file_path))
        else:
            loader = TextLoader(str(file_path), encoding="utf-8")

        documents.extend(loader.load())

    if not documents:
        raise FileNotFoundError(
            "No PDF or TXT files found in the data folder. Add agriculture documents to data/."
        )

    return documents


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def build_retriever():
    load_dotenv(ENV_FILE)

    documents = load_documents(DATA_DIR)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    chunks = splitter.split_documents(documents)
    print(f"Loaded {len(documents)} documents")
    print(f"Created {len(chunks)} chunks")

    allow_model_download = os.getenv("ALLOW_MODEL_DOWNLOAD", "").lower() in TRUE_VALUES

    try:
        embedding_model = HuggingFaceEmbeddings(
            model_name="BAAI/bge-small-en-v1.5",
            model_kwargs={"local_files_only": not allow_model_download},
        )
    except Exception as error:
        print("Could not load BGE embeddings from Hugging Face.")
        print(f"Reason: {error}")
        print("Using local fallback embeddings for this run.")
        embedding_model = LocalHashEmbeddings()

    vectorstore = FAISS.from_documents(
        documents=chunks,
        embedding=embedding_model,
    )
    print("FAISS vector store created")

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4},
    )

    return retriever


def build_rag_chain():
    load_dotenv(ENV_FILE)

    google_api_key = os.getenv("GOOGLE_API_KEY")
    if not google_api_key or google_api_key == "your_gemini_api_key_here":
        raise EnvironmentError(
            "GOOGLE_API_KEY is missing. Create agriculture_rag/.env and add your Gemini API key."
        )

    retriever = build_retriever()

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash-lite",
        temperature=0.4,
    )

    prompt = ChatPromptTemplate.from_template(
        """
You are an expert Agriculture AI Assistant.
Answer the question ONLY from the provided context.
If the answer is not available in context, say:
"I could not find relevant agricultural information."

Context:
{context}

Question:
{question}

Answer:
"""
    )

    return (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )


def answer_from_documents(question: str, retriever=None):
    if retriever is None:
        retriever = build_retriever()

    docs = retriever.invoke(question)
    context = format_docs(docs).strip()

    if not context:
        return "I could not find relevant agricultural information."

    return (
        "I could not reach the Gemini API, so here is the most relevant information "
        "from the local agriculture documents:\n\n"
        f"{context}"
    )


def main():
    try:
        rag_chain = build_rag_chain()
        retriever = None
    except EnvironmentError as error:
        print(error)
        print("Running in local document-answer mode.")
        rag_chain = None
        retriever = build_retriever()

    print("\n===== AGRICULTURE RAG CHATBOT =====")
    print("Type 'exit' to quit\n")

    while True:
        user_question = input("You: ").strip()

        if user_question.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break

        if not user_question:
            continue

        try:
            if rag_chain is None:
                response = answer_from_documents(user_question, retriever)
            else:
                response = rag_chain.invoke(user_question)
            print("\nAI:")
            print(response)
        except Exception as error:
            print("\nAI:")
            print(answer_from_documents(user_question, retriever))
            print(f"Reason: {error}")
        print("\n" + "=" * 50 + "\n")


if __name__ == "__main__":
    main()
