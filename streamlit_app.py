import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage
import json

# Assuming these are defined in previous cells or imported from another file
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
import google.generativeai as genai
from langchain_google_genai import ChatGoogleGenerativeAI


GOOGLE_API_KEY =  st.secrets["GOOGLE_API_KEY"]
llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", google_api_key=GOOGLE_API_KEY)

from langgraph.graph.message import add_messages
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def chat_node(state: ChatState):
    messages = state['messages']
    response = llm.invoke(messages)
    return {'messages': [response]}

checkpointer = MemorySaver()
graph = StateGraph(ChatState)
graph.add_node('chat_node', chat_node)
graph.add_edge(START, 'chat_node')
graph.add_edge('chat_node', END)
chatbot = graph.compile(checkpointer = checkpointer)

# Assuming run_chatbot is defined
def run_chatbot(user_message: str, thread_id: str = '1'):
    """
    Runs the LangGraph chatbot with the given user message and thread ID.
    """
    config = {'configurable': {'thread_id': thread_id}}
    
    # Use the entire conversation from session state
    response = chatbot.invoke({'messages': st.session_state.messages}, config=config)
    
    return response['messages'][-1].content


st.set_page_config(page_title="LangGraph Chatbot UI")
st.title("LangGraph Chatbot")
st.write("Welcome to the LangGraph Chatbot UI! Interact with the chatbot below.")

with st.sidebar:
    st.title("Settings and Options")
    st.write("Future features can be added here.")

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

    st.subheader("Chatbot State")
    # Assuming 'chatbot' and 'config' are available globally or passed in
    # Note: Displaying the full state might be verbose, consider a summary
    try:
        # Need to define or get the config for the state
        # Assuming config was set for thread_id '1' in the chat
        config_for_state = {'configurable': {'thread_id' : '1'}} # Use the same thread_id as the chat
        snapshot = chatbot.get_state(config = config_for_state)
        # Convert messages to dictionaries before JSON serialization
        serializable_messages = []
        for message in snapshot.values.get('messages', []):
            # Ensure message and its attributes are not None before accessing
            content = getattr(message, 'content', None)
            message_type = getattr(message, 'type', None)
            additional_kwargs = getattr(message, 'additional_kwargs', {})

            serializable_messages.append({'content': content, 'type': message_type, 'additional_kwargs': additional_kwargs})

        serializable_state = {'messages': serializable_messages}

        st.json(serializable_state)
    except Exception as e:
        st.error(f"Could not retrieve chatbot state: {e}")


if 'messages' not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    if isinstance(message, HumanMessage):
        with st.chat_message("human"):
            st.write(message.content)
    elif isinstance(message, AIMessage):
        with st.chat_message("ai"):
            st.write(message.content)

if user_input := st.chat_input("Type your message here..."):
    # Add user message to session state
    st.session_state.messages.append(HumanMessage(content=user_input))

    # Run the chatbot and get the response
    # Assuming 'run_chatbot' is defined and 'config' is available
    chatbot_response = run_chatbot(user_input, thread_id='1') # Using thread_id='1' for simplicity

    # Add chatbot response to session state
    st.session_state.messages.append(AIMessage(content=chatbot_response))

    # Rerun the app to display the new messages
    st.rerun()

