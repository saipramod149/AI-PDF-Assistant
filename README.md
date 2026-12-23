# AI PDF Assistant — Sure Pramod

Streamlit public retrieval demonstration for my Gemini RAG project. Text-based PDF extraction, page-aware LangChain chunking, SentenceTransformer embeddings and FAISS cosine search. The hosted version uses all-MiniLM-L6-v2, a smaller embedding model to reduce memory use. The original notebook uses all-mpnet-base-v2; set EMBEDDING_MODEL=sentence-transformers/all-mpnet-base-v2 locally if desired.

No Gemini API calls or credentials are needed for this public demo. The original project contains the Gemini generation stage. No OCR or persistent vector database.

## Deploy to Streamlit Community Cloud
1. Create a public GitHub repository named AI-PDF-Assistant and upload the files from this package to its root (extract the ZIP first).
2. At https://share.streamlit.io/ select Create app, then deploy an existing GitHub app.
3. Select the new repository, main branch and main file path streamlit_app.py. Select Python 3.12 if prompted.
4. Deploy with no secrets. My suggested subdomain is sure-pramod-ai-pdf-assistant, subject to availability.
5. Wait for build completion, use the sample PDF, build index, and ask "What is the project budget?" The source on PDF page 1 contains INR 85,000. Check public access while signed out.

## Run locally
Linux Python 3.12 recommended (requirements use CPU-only Linux-compatible PyTorch).
```
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Original project: https://github.com/saipramod149/Gemini_RAG_Project
Portfolio: https://saipramod149.github.io/
