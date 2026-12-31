import json
from pathlib import Path

from pypdf import PdfReader

# Folders (worked out from where this file is saved)
PROJECT = Path(__file__).resolve().parent.parent
DOCS = PROJECT / "documents"
OUTPUT = PROJECT / "source_code" / "chunks.json"

CHUNK_SIZE = 150  # words in each piece
OVERLAP = 30      # words repeated in the next piece

chunks = []

for pdf in DOCS.glob("*.pdf"):
    reader = PdfReader(pdf)
    for page_number, page in enumerate(reader.pages, start=1):
        words = (page.extract_text() or "").split()

        # Cut the page into overlapping pieces
        for start in range(0, len(words), CHUNK_SIZE - OVERLAP):
            piece = " ".join(words[start:start + CHUNK_SIZE])
            chunks.append({"text": piece, "source": pdf.name, "page": page_number})
            if start + CHUNK_SIZE >= len(words):
                break

with open(OUTPUT, "w", encoding="utf-8") as f:
    json.dump(chunks, f, ensure_ascii=False, indent=2)

print(f"Created {len(chunks)} chunks")
if chunks:
    print("First chunk:", chunks[0]["text"][:300])
else:
    print("No text found. Check that your PDFs are in 'documents' and are not scanned.")