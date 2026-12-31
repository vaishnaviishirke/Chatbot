import json
from pathlib import Path

import faiss
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

SOURCE = Path(__file__).resolve().parent
LLM_NAME = "HuggingFaceTB/SmolLM2-360M-Instruct"  # small model for free hosting

# Load the saved chunks and search index
with open(SOURCE / "chunks.json", encoding="utf-8") as f:
    chunks = json.load(f)
index = faiss.read_index(str(SOURCE / "index.faiss"))

# Load the two models
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
tokenizer = AutoTokenizer.from_pretrained(LLM_NAME)
llm = AutoModelForCausalLM.from_pretrained(LLM_NAME, dtype="auto")
llm.lm_head.weight = llm.get_input_embeddings().weight  # share the weights

# Prompt engineering: one rule for document questions, one for normal chat
DOC_PROMPT = (
    "You are an industrial robotics assistant. "
    "Answer only from the given context, in simple and short sentences. "
    "If the answer is not in the context, say exactly: Not found in the documents."
)
CHAT_PROMPT = "You are a friendly assistant. Reply in simple and short sentences."

MIN_SCORE = 0.35  # below this, the question is treated as normal chat


DOCS = SOURCE.parent / "documents"


def rebuild():
    """Read all PDFs again and update the search index."""
    global chunks, index
    new_chunks = []
    for pdf in DOCS.glob("*.pdf"):
        for number, page in enumerate(PdfReader(pdf).pages, start=1):
            words = (page.extract_text() or "").split()
            for start in range(0, len(words), 120):  # 150 words, 30 overlap
                piece = " ".join(words[start:start + 150])
                new_chunks.append({"text": piece, "source": pdf.name, "page": number})
                if start + 150 >= len(words):
                    break
    if not new_chunks:
        return 0

    vectors = embedder.encode([c["text"] for c in new_chunks], normalize_embeddings=True)
    new_index = faiss.IndexFlatIP(vectors.shape[1])
    new_index.add(vectors)

    # Save, so the documents are still there after a restart
    with open(SOURCE / "chunks.json", "w", encoding="utf-8") as f:
        json.dump(new_chunks, f, ensure_ascii=False)
    faiss.write_index(new_index, str(SOURCE / "index.faiss"))
    chunks, index = new_chunks, new_index
    return len(chunks)


def answer(question):
    # 1. Find the 2 closest chunks
    query = embedder.encode([question], normalize_embeddings=True)
    scores, ids = index.search(query, 2)

    # 2. Choose: document answer or normal chat
    if scores[0][0] >= MIN_SCORE:
        found = [chunks[i] for i in ids[0]]
        context = "\n\n".join(c["text"] for c in found)
        system = DOC_PROMPT
        user = f"Context:\n{context}\n\nQuestion: {question}"
        pages = sorted({c["page"] for c in found})
    else:
        system = CHAT_PROMPT
        user = question
        pages = ["none (general answer, not from the document)"]

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    )

    # 3. Let the AI write the answer
    output = llm.generate(**inputs, max_new_tokens=100, do_sample=False)
    new_tokens = output[0][inputs["input_ids"].shape[1]:]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True)

    return text, pages


if __name__ == "__main__":
    while True:
        question = input("\nYou: ").strip()
        if question.lower() == "exit":
            break
        if not question:
            continue
        print("Thinking...")
        text, pages = answer(question)
        print("Bot:", text)
        print("Pages searched:", pages)
