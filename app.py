"""Streamlit entry point.

Run with:
    streamlit run app.py
"""

import streamlit as st

st.set_page_config(page_title="RAG Dataset Chatbot", page_icon="assets/logo_icon.svg", layout="wide")
st.logo("assets/logo.svg", size="large", icon_image="assets/logo_icon.svg")

# Streamlit forgets a widget's value when a page that does not draw the widget
# runs (e.g. the Evaluation page). Re-assigning it keeps the dataset choice, so
# an uploaded dataset stays active after switching pages.
if "dataset_choice" in st.session_state:
    st.session_state.dataset_choice = st.session_state.dataset_choice

navigation = st.navigation(
    [
        st.Page("ui/chat_page.py", title="Chatbot", icon=":material/forum:", default=True),
        st.Page("ui/evaluation_page.py", title="Evaluation", icon=":material/insights:"),
    ],
    position="top",
)
navigation.run()
