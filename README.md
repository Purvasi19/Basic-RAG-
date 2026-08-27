# Basic RAG Using Qwen on Cat Facts

## Project Overview

This project implements a **basic Retrieval-Augmented Generation (RAG)** pipeline using a small dataset containing facts about cats.

The objective is to understand how a RAG system combines **information retrieval** with a **Large Language Model (LLM)** to generate answers based on relevant information retrieved from a knowledge base.

In this project, **Qwen** is used as the generative language model, while sentence embeddings and **cosine similarity** are used to retrieve relevant cat facts.

---

##  What is RAG?

**Retrieval-Augmented Generation (RAG)** is a technique that allows a language model to generate answers using information retrieved from an external knowledge base.

Instead of asking the language model to answer only from its pretrained knowledge, RAG follows this process:

```text
User Question
      ↓
Convert Question into Embedding
      ↓
Search Knowledge Base
      ↓
Calculate Similarity
      ↓
Retrieve Relevant Facts
      ↓
Provide Facts + Question to Qwen
      ↓
Generate Answer
```

This helps the model produce answers that are grounded in the provided information.

---

## Dataset

The project uses a small **cat facts dataset** containing factual information about domestic cats.

Example:

```text
Domestic cats belong to the species Felis catus.

Cats communicate using sounds such as meowing,
purring, hissing, and growling.

Cats have excellent night vision.
```

The dataset acts as the **knowledge base** for the RAG system.

The model is expected to answer questions using the retrieved information from this dataset rather than relying only on its pretrained knowledge.

---

##  Language Model

### Qwen

A **Qwen** language model is used as the generation component of the RAG pipeline.

Qwen receives:

1. The user's question
2. The relevant context retrieved from the cat-facts knowledge base

It then generates the final response based on the supplied context.

Conceptually:

```text
Retrieved Context
       +
User Question
       ↓
      Qwen
       ↓
Generated Answer
```

---

## Embeddings

To retrieve relevant information, the text is converted into numerical representations called **embeddings**.

An embedding represents the semantic meaning of a piece of text as a vector of numbers.

For example:

```text
"Domestic cats belong to Felis catus."
                 ↓
        Embedding Model
                 ↓
[0.12, -0.34, 0.56, ..., 0.21]
```

Each fact in the knowledge base is converted into an embedding.

The user's question is also converted into an embedding.

This allows the system to compare the meaning of the question with the meaning of the stored facts.

---

## Cosine Similarity

**Cosine similarity** is used to measure how similar two embedding vectors are.

The similarity between the query embedding and a document embedding is calculated as:

```text
                 A · B
Cosine Similarity = ───────
                   |A||B|
```

where:

* `A` = query embedding
* `B` = document embedding
* `A · B` = dot product of the two vectors
* `|A|` and `|B|` = magnitudes of the vectors

The resulting score indicates how semantically similar the two texts are.

```text
Higher similarity score
        ↓
More relevant document
```

The documents with the highest similarity scores are selected as the retrieved context.

---

## RAG Pipeline

The complete pipeline consists of two major stages.

### 1. Retrieval

The system first searches the cat-facts knowledge base.

```text
Cat Facts Dataset
       ↓
Generate embeddings
       ↓
Store embeddings
       ↓

User Question
       ↓
Generate query embedding
       ↓
Cosine Similarity
       ↓
Rank documents
       ↓
Top relevant facts
```

### 2. Generation

The retrieved facts are then passed to Qwen along with the original question.

```text
Retrieved Facts
      +
Question
      ↓
Prompt Construction
      ↓
Qwen
      ↓
Final Answer
```

---

## 💬 Example

### Question

```text
What species do domestic cats belong to?
```

### Retrieved Context

```text
Domestic cats belong to the species Felis catus.
```

### Qwen Input

```text
Use ONLY the context below to answer the question.

Context:
Domestic cats belong to the species Felis catus.

Question:
What species do domestic cats belong to?
```

### Generated Answer

```text
Domestic cats belong to the species Felis catus.
```

The answer is therefore **grounded in the retrieved context**.

---

## Architecture

```text
                ┌───────────────────┐
                │   Cat Facts       │
                │   Knowledge Base  │
                └─────────┬─────────┘
                          │
                          ↓
                ┌───────────────────┐
                │ Embedding Model   │
                └─────────┬─────────┘
                          │
                          ↓
                ┌───────────────────┐
                │ Document          │
                │ Embeddings        │
                └─────────┬─────────┘
                          │
                          │
User Question ────────────┤
                          ↓
                ┌───────────────────┐
                │ Query Embedding   │
                └─────────┬─────────┘
                          ↓
                ┌───────────────────┐
                │ Cosine Similarity │
                └─────────┬─────────┘
                          ↓
                ┌───────────────────┐
                │ Relevant Context  │
                └─────────┬─────────┘
                          ↓
                ┌───────────────────┐
                │      Qwen         │
                │   LLM Generator   │
                └─────────┬─────────┘
                          ↓
                ┌───────────────────┐
                │   Final Answer    │
                └───────────────────┘
```

---

## Technologies Used

* Python
* PyTorch
* Hugging Face Transformers
* Qwen
* Sentence Embeddings
* NumPy
* Scikit-learn
* Cosine Similarity

---

## Project Workflow

```text
Cat Facts Dataset
       ↓
Load Dataset
       ↓
Preprocess Facts
       ↓
Generate Document Embeddings
       ↓
Generate Query Embedding
       ↓
Calculate Cosine Similarity
       ↓
Retrieve Top-K Relevant Facts
       ↓
Construct RAG Prompt
       ↓
Pass Context + Question to Qwen
       ↓
Generate Final Answer
```

---

##  Objective

The main objective of this experiment is to understand the fundamental components of a **Retrieval-Augmented Generation system**.

The project demonstrates:

* How documents are converted into embeddings
* How semantic similarity is calculated
* How relevant documents are retrieved
* How retrieved information is provided to an LLM
* How Qwen generates a context-aware answer

---

## Future Improvements

This basic RAG system can be extended by:

* Using a larger knowledge base
* Splitting large documents into smaller chunks
* Using a vector database such as FAISS
* Experimenting with different embedding models
* Implementing Top-K retrieval
* Adding reranking
* Evaluating retrieval accuracy
* Comparing different Qwen models
* Applying the same pipeline to the **Assamese motifs metadata generation project**

---

## Key Takeaway

This project provides a simple implementation of **Retrieval-Augmented Generation** using a cat-facts knowledge base and Qwen.

The experiment demonstrates the complete RAG process:

**Retrieve relevant information → provide it as context → generate a grounded answer.**
