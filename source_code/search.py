import json
from pathlib import Path

import faiss
from sentence_transformers import SentenceTransformer

SOURCE = Path(__file__).resolve().parent

with open(SOURCE / "chunks.json", encoding="utf-8") as f:
    chunks = json.load(f)

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Turn every chunk into numbers (embeddings)
embeddings = model.encode(
    [c["text"] for c in chunks],
    normalize_embeddings=True,
    show_progress_bar=True,
)

# Store the numbers in FAISS and save it for later steps
index = faiss.IndexFlatIP(embeddings.shape[1])
index.add(embeddings)
faiss.write_index(index, str(SOURCE / "index.faiss"))
print("Saved", index.ntotal, "chunks in index.faiss")

# Test the search
while True:
    question = input("\nAsk a question (or type exit): ").strip()
    if question.lower() == "exit":
        break
    if not question:
        continue

    query = model.encode([question], normalize_embeddings=True)
    scores, ids = index.search(query, 3)

    for score, i in zip(scores[0], ids[0]):
        chunk = chunks[i]
        print(f"\n--- Page {chunk['page']} | match score {score:.2f} ---")
        print(chunk["text"][:400])