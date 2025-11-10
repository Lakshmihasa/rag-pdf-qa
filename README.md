\# RAG PDF Q\&A (Streamlit + LangChain)



Upload PDFs → index with SentenceTransformers → ask grounded questions with an LLM.

This build uses an in-memory vector store (DocArrayInMemorySearch) to avoid native build issues on Windows.



\## Run locally

1\) Create venv, activate

2\) `pip install -r requirements.txt`

3\) `streamlit run app.py`



\## Deploy on Streamlit Community Cloud

\- Main file: `app.py`

\- Add secret: `OPENAI\_API\_KEY = "sk-..."` (App menu → ⋮ → Edit secrets)



