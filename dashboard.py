import streamlit as st
from semantic_search import search_papers
from research_ranker import rank_results

st.title("AI Research Intelligence Platform")

query = st.text_input("Enter research topic")

if query:

    results = search_papers(query)

    ranked = rank_results(results)

    st.write(ranked[[
        "title",
        "field",
        "year",
        "citations",
        "impact_score"
    ]])