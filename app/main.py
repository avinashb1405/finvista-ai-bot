"""FinVista Capital - Enterprise Financial Intelligence Assistant (Streamlit UI)."""

import streamlit as st
from pathlib import Path

from app.rag.document_loader import DocumentLoader
from app.rag.chunker import TextChunker
from app.rag.vector_store import VectorStore
from app.rag.retriever import Retriever
from app.rag.generator import ResponseGenerator
from app.rag.memory import ConversationMemory
from app.utils.config import settings
from app.utils.logger import get_logger

logger = get_logger(__name__)

st.set_page_config(
    page_title="FinVista Intelligence Assistant",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>

.main-header{
    font-size:2rem;
    font-weight:700;
    color:#1a365d;
}

.sub-header{
    color:#4a5568;
    margin-bottom:1.5rem;
}

.citation-card{
    background:#1e293b;
    color:white;
    padding:15px;
    border-left:5px solid #3b82f6;
    border-radius:10px;
    margin-bottom:12px;
}

.citation-text{
    white-space:pre-wrap;
    color:#e2e8f0;
}

</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def get_vector_store():
    return VectorStore()


@st.cache_resource
def get_retriever():
    return Retriever(get_vector_store())


def init_session_state():
    defaults = {
        "memory": ConversationMemory(),
        "messages": [],
        "processing": False,
    }

    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def process_uploaded_file(uploaded_file):

    loader = DocumentLoader()
    chunker = TextChunker()
    vector_store = get_vector_store()

    content = uploaded_file.read()

    document = loader.load_from_bytes(
        uploaded_file.name,
        content
    )

    chunks = chunker.chunk_document(document)

    count = vector_store.add_chunks(chunks)

    upload_path = Path(settings.upload_dir) / uploaded_file.name
    upload_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    upload_path.write_bytes(content)

    return count


def render_citations(citations):

    if not citations:
        st.info("No source citations available.")
        return

    with st.expander("📎 Source Citations", expanded=True):

        for i, cite in enumerate(citations, 1):

            filename = cite.get(
                "filename",
                "Unknown File"
            )

            chunk = cite.get(
                "chunk_index",
                0
            ) + 1

            score = round(
                float(
                    cite.get(
                        "score",
                        0
                    )
                ),
                3
            )

            excerpt = cite.get(
                "excerpt",
                ""
            )

            if not excerpt:
                excerpt = "No excerpt available."

            st.markdown(
                f"""
<div class="citation-card">

<div style="font-size:18px;font-weight:700;">
📄 Source {i}
</div>

<br>

<b>File:</b> {filename}<br>
<b>Chunk:</b> {chunk}<br>
<b>Relevance:</b> {score}

<hr>

<div class="citation-text">
{excerpt}
</div>

</div>
""",
                unsafe_allow_html=True,
            )


def render_sidebar():

    with st.sidebar:

        st.image(
            "https://img.icons8.com/fluency/48/bank-building.png",
            width=48,
        )

        st.title("FinVista Capital")

        st.caption(
            "Enterprise Financial Intelligence"
        )

        st.divider()

        st.subheader("📁 Document Upload")

        uploaded_files = st.file_uploader(
            "Upload financial documents (PDF)",
            type=["pdf"],
            accept_multiple_files=True,
        )

        if uploaded_files and st.button(
            "Process Documents",
            type="primary",
            use_container_width=True,
        ):

            with st.spinner(
                "Processing documents..."
            ):

                total_chunks = 0

                for file in uploaded_files:

                    try:

                        chunks = process_uploaded_file(
                            file
                        )

                        total_chunks += chunks

                        st.success(
                            f"✅ {file.name} indexed"
                        )

                    except Exception as e:

                        st.error(
                            f"{file.name}: {e}"
                        )

                st.info(
                    f"Total Chunks: {total_chunks}"
                )

        st.divider()

        st.subheader("📚 Indexed Documents")

        vector_store = get_vector_store()

        docs = vector_store.list_documents()

        if docs:

            for doc in docs:

                c1, c2 = st.columns(
                    [3, 1]
                )

                with c1:
                    st.text(
                        f"📄 {doc}"
                    )

                with c2:

                    if st.button(
                        "🗑️",
                        key=doc
                    ):

                        vector_store.delete_document(
                            doc
                        )

                        st.rerun()

        else:

            st.info(
                "No documents indexed."
            )

        st.divider()

        st.metric(
            "Documents",
            len(docs)
        )

        st.metric(
            "Chunks",
            vector_store.get_document_count()
        )

        st.divider()

        if st.button(
            "🗑️ Clear Conversation",
            use_container_width=True,
        ):

            st.session_state.memory.clear()

            st.session_state.messages = []

            st.rerun()

        st.divider()

        st.caption(
            f"LLM: {settings.llm_provider.upper()}"
        )

        st.caption(
            f"Embeddings: {settings.embedding_model}"
        )


def render_chat():

    st.markdown(
        '<p class="main-header">📊 FinVista Intelligence Assistant</p>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<p class="sub-header">Ask questions about enterprise financial documents</p>',
        unsafe_allow_html=True,
    )

    for msg in st.session_state.messages:

        with st.chat_message(
            msg["role"]
        ):

            st.markdown(
                msg["content"]
            )

            if msg.get(
                "citations"
            ):

                render_citations(
                    msg["citations"]
                )

    if prompt := st.chat_input(
        "Ask a question..."
    ):

        vector_store = get_vector_store()

        if (
            vector_store.get_document_count()
            == 0
        ):

            st.warning(
                "Upload documents first."
            )

            return

        st.session_state.messages.append(
            {
                "role": "user",
                "content": prompt,
            }
        )

        st.session_state.memory.add_user_message(
            prompt
        )

        with st.chat_message(
            "user"
        ):

            st.markdown(
                prompt
            )

        with st.chat_message(
            "assistant"
        ):

            with st.spinner(
                "Generating answer..."
            ):

                try:

                    retriever = get_retriever()

                    chunks = retriever.retrieve(
                        prompt
                    )

                    context = (
                        retriever.format_context(
                            chunks
                        )
                    )

                    citations = (
                        retriever.get_citations(
                            chunks
                        )
                    )

                    generator = ResponseGenerator()

                    history = (
                        st.session_state.memory
                        .get_messages_for_llm()[:-1]
                    )

                    response = (
                        generator.generate(
                            prompt,
                            context,
                            history,
                        )
                    )

                    st.markdown(
                        response
                    )

                    render_citations(
                        citations
                    )

                    st.session_state.memory.add_assistant_message(
                        response,
                        citations,
                    )

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": response,
                            "citations": citations,
                        }
                    )

                except Exception as e:

                    st.error(
                        f"Error: {e}"
                    )

                    logger.error(
                        str(e)
                    )


def main():

    init_session_state()

    render_sidebar()

    render_chat()


if __name__ == "__main__":
    main()