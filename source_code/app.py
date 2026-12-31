import streamlit as st

from chatbot import DOCS, answer, rebuild  # models load only once

st.title(" Chatbot")
st.caption("Ask questions")

# Sidebar: upload and list documents
with st.sidebar:
    st.header("Upload documents")
    files = st.file_uploader("Choose PDF files", type="pdf", accept_multiple_files=True)

    if st.button("Add documents") and files:
        DOCS.mkdir(exist_ok=True)
        for file in files:
            (DOCS / file.name).write_bytes(file.getvalue())
        with st.spinner("Reading documents..."):
            total = rebuild()
        if total:
            st.success(f"Done. {total} chunks ready.")
        else:
            st.error("No text found. The PDF may be scanned.")

    st.subheader("Uploaded documents")
    for pdf in sorted(DOCS.glob("*.pdf")):
        st.write("📄", pdf.name)

# Remember old messages
if "messages" not in st.session_state:
    st.session_state.messages = []

# Show old messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["text"])

# Chat box
question = st.chat_input("Type your question")

if question:
    st.session_state.messages.append({"role": "user", "text": question})
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            reply, _ = answer(question)
        st.write(reply)

    st.session_state.messages.append({"role": "assistant", "text": reply})