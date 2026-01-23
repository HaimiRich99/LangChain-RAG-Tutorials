
# 📚 RAG with Pytorch, HuggingFace and LangChain Tutorials

A collection of hands‑on Jupyter notebooks demonstrating essential **Retrieval‑Augmented Generation (RAG)** workflows using **LangChain**.  
These tutorials walk through the core building blocks of modern RAG systems: loading data, chunking, embedding, vector search, retrieval strategies, and end‑to‑end pipelines with different frameworks.

This repository is ideal for anyone who wants to understand how to build practical, production‑ready RAG applications.

---

## 🚀 What You’ll Learn

- How to load and preprocess documents  
- How to chunk text effectively for retrieval  
- How to embed documents using various embedding models  
- How to build vectorstores and perform similarity search  
- How to construct retrievers and advanced retrieval strategies  
- How to build RAG pipelines using:
  - LangChain core components  
  - Hugging Face models  
  - PyTorch‑based LLMs  

---

## 📁 Repository Structure

The repository currently includes the following notebooks :

| Notebook | Description |
|---------|-------------|
| **LangChain_text_splitter.ipynb** | Introduction to LangChain’s text‑splitting utilities. Learn how to chunk documents optimally for embedding and retrieval. |
| **Load,Chunk,Embed and Retrieve Documents on LangChain.ipynb** | A full walkthrough of the basic RAG pipeline: loading documents → chunking → embedding → storing → retrieving. |
| **LangChain Advanced Retriever.ipynb** | Explore advanced retrieval strategies such as multi‑query, contextual compression, and hybrid retrieval. |
| **RAG_with_Hugging_Face.ipynb** | Build a RAG pipeline using Hugging Face models for embeddings and generation. |
| **RAG_with_Pytorch.ipynb** | Implement a RAG workflow using PyTorch‑based LLMs and custom inference logic. |
| **Build_Smarter_AI_Apps_Empower_LLMs_with_LangChain.ipynb** | A higher‑level tutorial showing how to combine LangChain components to build more capable AI applications. |

---

## 🛠️ Requirements

To run the notebooks, install the core dependencies:

```bash
pip install langchain langchain-community langchain-core
pip install sentence-transformers
pip install faiss-cpu
pip install transformers
pip install torch
```

Depending on the notebook, you may also need:

```bash
pip install datasets
pip install huggingface_hub
```

---

## ▶️ How to Use This Repository

1. Clone the repo:
   ```bash
   git clone https://github.com/HaimiRich99/LangChain-RAG-Tutorials-.git
   ```
2. Install the dependencies.
3. Launch Jupyter:
   ```bash
   jupyter notebook
   ```
4. Open any notebook and run it cell by cell.

---

## 🧼 Notebook Metadata

All notebooks have been cleaned (outputs + metadata removed) to ensure they render correctly on GitHub and remain lightweight.

---

## 🤝 Contributing

Feel free to open issues or submit pull requests if you want to:

- Add new RAG tutorials  
- Improve explanations  
- Add examples with different vectorstores or LLMs  

---
- a **short description for each notebook’s header**  

Just tell me what style you prefer.
