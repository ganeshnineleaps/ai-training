
import json
from pathlib import Path

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# Load FAQ data
with open("faqs.json", "r", encoding="utf-8") as file:
    faqs = json.load(file)

# Convert FAQs into LangChain documents
documents = []

for faq in faqs:
    text = (
        f"Question: {faq['question']}\n"
        f"Answer: {faq['answer']}"
    )

    documents.append(
        Document(
            page_content=text,
            metadata={
                "faq_id": faq["id"],
                "question": faq["question"]
            }
        )
    )

# Local Hugging Face embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Persistent ChromaDB
vectorstore = Chroma(
    collection_name="shopping_faqs",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)

# Add/update FAQ documents
vectorstore.add_documents(
    documents=documents,
    ids=[faq["id"] for faq in faqs]
)

print(f"Successfully indexed {len(documents)} FAQs.")
print("Vector database saved in ./chroma_db")
