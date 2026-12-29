# Streamlit UI for rag.py. Run with: streamlit run app.py
import streamlit as st
import rag

SAMPLES = [
    "What is the default reporting interval on firmware 2.x?",
    "What does error code E07 mean?",
    "How do I calibrate the soil probe?",
]

st.set_page_config(page_title="AgriSense Manual Chat", page_icon="🌱")


@st.cache_resource(show_spinner="Loading the AgriSense manual...")
def load():
    return rag.setup()


def show_sources(sources):
    pages = sorted({page for page, _ in sources})
    with st.expander(f"Source pages searched: {', '.join(map(str, pages))}"):
        for page, text in sources:
            st.caption(f"Page {page}")
            st.text(text)


st.title("🌱 AgriSense Manual Chat")
st.caption("Ask about the AgriSense AS-200 soil sensor. Runs locally with Ollama.")

messages = st.session_state.setdefault("messages", [])

with st.sidebar:
    st.subheader("Try a question")
    clicked = None
    for sample in SAMPLES:
        if st.button(sample, use_container_width=True):
            clicked = sample
    st.divider()
    if st.button("Clear chat", use_container_width=True):
        messages.clear()

for message in messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "sources" in message:
            show_sources(message["sources"])

question = st.chat_input("Your question") or clicked

if question:
    messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            retriever, llm = load()
            with st.spinner("Searching the manual..."):
                reply, found = rag.answer(question, retriever, llm)
        except Exception as error:
            st.error(f"Could not get an answer. Is Ollama running?\n\n{error}")
        else:
            sources = [(doc.metadata["page"], doc.page_content) for doc in found]
            st.markdown(reply)
            show_sources(sources)
            messages.append(
                {"role": "assistant", "content": reply, "sources": sources})
