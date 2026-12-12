"""Streamlit entry point.

Run with:
    streamlit run app.py
"""

import streamlit as st

st.set_page_config(page_title="RAG Dataset Chatbot", page_icon="💬", layout="wide")

navigation = st.navigation(
    [
        st.Page("ui/chat_page.py", title="Chatbot", icon="💬", default=True),
        st.Page("ui/evaluation_page.py", title="Evaluation", icon="📊"),
    ]
)
navigation.run()
