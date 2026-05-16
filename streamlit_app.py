import streamlit as st

from app import DATA_DIR, ENV_FILE, answer_from_documents, build_rag_chain, build_retriever, load_documents


st.set_page_config(
    page_title="Agriculture RAG Chatbot",
    layout="centered",
)


@st.cache_resource(show_spinner=False)
def get_rag_resources():
    retriever = build_retriever()
    try:
        rag_chain = build_rag_chain()
    except EnvironmentError:
        rag_chain = None

    return rag_chain, retriever


def get_document_count():
    try:
        return len(load_documents(DATA_DIR))
    except Exception:
        return 0


st.title("Agriculture RAG Chatbot")
st.caption("Ask questions from the agriculture documents in the data folder.")

with st.sidebar:
    st.header("Project Status")
    st.write(f"Documents loaded: {get_document_count()}")
    st.write(f"Data folder: `{DATA_DIR.name}/`")
    st.write(f"Environment file: `{ENV_FILE.name}`")

    if st.button("Reset Chat", use_container_width=True):
        st.session_state.messages = []
        st.cache_resource.clear()
        st.rerun()


if "messages" not in st.session_state:
    st.session_state.messages = []


try:
    rag_chain, retriever = get_rag_resources()
except Exception as error:
    st.error(str(error))
    st.info("Check your data files and install all packages from requirements.txt.")
    st.stop()

if rag_chain is None:
    st.warning("Gemini API key is missing. The app is using local document-answer mode.")


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


user_question = st.chat_input("Ask an agriculture question")

if user_question:
    st.session_state.messages.append({"role": "user", "content": user_question})

    with st.chat_message("user"):
        st.markdown(user_question)

    with st.chat_message("assistant"):
        with st.spinner("Searching agriculture documents..."):
            try:
                if rag_chain is None:
                    answer = answer_from_documents(user_question, retriever)
                else:
                    answer = rag_chain.invoke(user_question)
            except Exception as error:
                answer = answer_from_documents(user_question, retriever)
                answer += f"\n\nLLM error: `{error}`"

        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
