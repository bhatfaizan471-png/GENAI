from dotenv import load_dotenv
load_dotenv()
from langchain_groq import ChatGroq
llm = ChatGroq(model_name="openai/gpt-oss-120b")
import streamlit as st #importing streamlit for creating a web app
st.title("My personal Chat Bot") #title of the web app
st.markdown("My Assitant build with langchain and Groq LLM") #description of the web app
query =st.chat_input("Ask Anything to me...") #taking input from user
if "messages" not in st.session_state:
    st.session_state.messages = []
for messages in st.session_state.messages:
    role = messages["role"]
    content =messages["content"]
    st.chat_message(role).markdown(content)
if query:
    st.session_state.messages.append({"role":"user","content":query})
    st.chat_message("user").markdown(query)
    res = llm.invoke(st.session_state.messages)
    st.chat_message("ai").markdown(res.content)
    st.session_state.messages.append({"role":"ai","content":res.content})