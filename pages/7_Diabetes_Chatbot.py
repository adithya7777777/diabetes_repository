
import streamlit as st

from nlp.document_reterival import retrieve_information
from nlp.Dataset_Query import answer_dataset_question


st.title("🤖 Diabetes Healthcare Chatbot")

st.write(
    "Ask questions about diabetes or explore findings from the dataset."
)

st.info(
    "Educational information only. This chatbot does not provide medical diagnosis."
)

if "messages" not in st.session_state:
    st.session_state.messages = []


if st.button("Clear Chat"):
    st.session_state.messages = []
    st.rerun()


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


question = st.chat_input("Ask your question...")


if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    answer = None

    try:
        answer = answer_dataset_question(question)
    except Exception as e:
        answer = f"Dataset analysis error: {e}"

    if answer is None:
        try:
            result = retrieve_information(question)

            if result:
                answer = result["content"]
            else:
                answer = "Sorry, I couldn't find relevant information."

        except Exception as e:
            answer = f"Document retrieval error: {e}"

    st.session_state.messages.append({
        "role": "assistant",
        "content": str(answer)
    })

    st.rerun()
