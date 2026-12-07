# RAG with LangChain, Hugging Face and PyTorch: learning notebooks

My working notebooks from studying retrieval-augmented generation (RAG), from text chunking up to retrievers, chains and agents.

## What this is

These are learning notebooks, not a library. They are adapted from IBM Skills Network lab material (the original authors are credited at the end of each notebook). The main changes:

- IBM watsonx models replaced with open Hugging Face models (`Mistral-7B-Instruct-v0.2`, `all-mpnet-base-v2`, `bge-small-en-v1.5`, DPR, GPT-2) so the notebooks run on Google Colab without an IBM account
- some data sources swapped (Moby Dick from Project Gutenberg)
- a Chroma vector store plus similarity and MMR retrieval added to the embedding notebook

Outputs are stripped, so the notebooks show the code and explanations but no results until you run them.

> **Content note.** `1 RAG_with_Pytorch.ipynb` checks whether songs are suitable for children, so it uses the full lyrics of real songs, including explicit ones (for example *Straight Outta Compton*) that contain profanity and a racial slur. They are kept unchanged because an explicit example is exactly what the classifier must catch. They are not my words or views, and the lyrics belong to their rights holders.

## Notebooks

The number prefix is the suggested order.

| Notebook | What it covers |
|---|---|
| `1 LangChain_text_splitter.ipynb` | LangChain `Document` objects; `CharacterTextSplitter`, `RecursiveCharacterTextSplitter`, code-aware splitting (Python, JS, LaTeX), `MarkdownHeaderTextSplitter`, `HTMLHeaderTextSplitter` and `HTMLSectionSplitter` |
| `1 RAG_with_Hugging_Face.ipynb` | RAG built by hand with `transformers`: DPR context and question encoders, a FAISS `IndexFlatL2` index, t-SNE plots of the embeddings, then GPT-2 answers with and without the retrieved context, plus a sweep over generation parameters |
| `1 RAG_with_Pytorch.ipynb` | Mean-pooled BERT embeddings in PyTorch, used to match song lyrics against a bank of content-safety questions with dot-product and cosine similarity |
| `2 Load,Chunk,Embed and Retrieve Documents on LangChain.ipynb` | `TextLoader`, recursive chunking, `all-mpnet-base-v2` embeddings, a Chroma vector store, and similarity vs. MMR retrieval |
| `3 LangChain Advanced Retriever.ipynb` | Vector-store retriever (top-k, similarity-score threshold), `MultiQueryRetriever`, `SelfQueryRetriever` with metadata filters, and `ParentDocumentRetriever`, with Mistral-7B loaded in 4-bit as the LLM |
| `3 Build_Smarter_AI_Apps_Empower_LLMs_with_LangChain.ipynb` | A tour of LangChain: chat messages, prompt templates, few-shot example selectors, JSON and list output parsers, PDF and web loaders, Chroma, `RetrievalQA`, conversation memory, `LLMChain` and sequential chains, summarisation, a Python REPL tool, a ReAct agent and a pandas DataFrame agent |

## Run it

The easiest way is Google Colab. Open a notebook from GitHub (File → Open notebook → GitHub tab, paste this repo's URL) and run the cells in order. Each notebook installs its own pinned dependencies in its first code cell. Restart the runtime after that cell, as the notebooks say.

To run them locally instead:

```bash
git clone https://github.com/HaimiRich99/LangChain-RAG-Tutorials.git
cd LangChain-RAG-Tutorials
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install jupyter torch transformers sentence-transformers faiss-cpu
jupyter notebook
```

Notes:

- The notebooks pin LangChain 0.2.x. Several imports (e.g. `langchain.vectorstores`, `LLMChain`) are deprecated in newer LangChain releases.
- The two notebooks with a `3` prefix load Mistral-7B and need a GPU (a Colab T4 is enough for the 4-bit load in the Advanced Retriever notebook).
- Datasets are downloaded at runtime (Project Gutenberg and public IBM course URLs). Nothing is stored in the repo.

## Stack

Python, LangChain 0.2, Hugging Face `transformers` and `sentence-transformers`, PyTorch, FAISS, Chroma, scikit-learn (t-SNE), Jupyter / Colab.

## What I learned / next steps

- Chunk size and overlap matter as much as the embedding model. Small chunks embed precisely but lose context, which is the problem the parent-document retriever solves.
- Writing DPR + FAISS + GPT-2 retrieval by hand first made it clear what LangChain's retrievers and chains do under the hood.
- MMR and multi-query retrieval trade some relevance for coverage. Which one helps depends on how redundant the corpus is.
- Next: add a small evaluation set (questions with known source passages) to compare retrievers with recall@k instead of by eye, and port the notebooks to current LangChain (LCEL) APIs.
