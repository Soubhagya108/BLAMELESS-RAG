"""Mini J.A.R.V.I.S.: a RAG assistant that answers from your own notes."""
import re
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

load_dotenv(Path(__file__).with_name(".env"))  # loads GEMINI_API_KEY

# Tried in order: if one is busy, the next is used
MODELS = ["gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-3.8-flash"]  # fastest first
TOP_K = 3
DEBUG = False  # True shows retrieved notes and model attempts


def split_text(text, size=150, overlap=30):
    """Cut long text into pieces of `size` words that share `overlap` words."""
    words = text.split()
    for start in range(0, len(words), size - overlap):
        yield " ".join(words[start:start + size])
        if start + size >= len(words):
            break


def load_chunks(folder="notes"):
    """Read notes and PDFs. Returns a list of (source, text) pairs."""
    chunks = []
    for path in Path(folder).glob("*"):
        kind = path.suffix.lower()
        if kind in {".txt", ".md"}:
            for para in re.split(r"\n\s*\n", path.read_text(encoding="utf-8")):
                if para.strip():
                    chunks.append((path.name, para.strip()))
        elif kind == ".pdf":
            found = len(chunks)
            for number, page in enumerate(PdfReader(path).pages, start=1):
                for piece in split_text(page.extract_text() or ""):
                    chunks.append((f"{path.name} p.{number}", piece))
            if len(chunks) == found:
                print(f"No text found in {path.name} (it may be a scanned PDF).")
    return chunks


def answer(client, prompt):
    """Print the reply as it arrives. If a model fails, try the next one."""
    for model in MODELS:
        started = False
        start = time.perf_counter()
        try:
            for part in client.models.generate_content_stream(model=model, contents=prompt):
                if part.text:
                    if not started:
                        print("JARVIS: ", end="")
                        started = True
                    print(part.text, end="", flush=True)
            if started:
                print()
                if DEBUG:
                    print(f"   [{model} took {time.perf_counter() - start:.1f}s]")
                return
        except Exception as error:
            if DEBUG:
                print(f"   [{model} failed: {str(error)[:120]}]")
            if started:
                print("\nJARVIS: I was cut off. Please ask again.")
                return
    print("JARVIS: All models are unavailable right now. Please try again shortly.")


def main():
    chunks = load_chunks()
    if not chunks:
        raise SystemExit("Add some .txt, .md or .pdf files to the 'notes' folder.")

    embedder = SentenceTransformer("BAAI/bge-small-en-v1.5")
    vectors = embedder.encode([text for _, text in chunks], normalize_embeddings=True)
    # reads GEMINI_API_KEY; no hidden retries, 30 s timeout (value is in milliseconds)
    client = genai.Client(
        http_options={"timeout": 30_000, "retry_options": {"attempts": 1}}
    )

    print("JARVIS online. Type 'exit' to quit.")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() == "exit":
            break
        if not question:
            continue

        # 1. Retrieve
        scores = vectors @ embedder.encode(question, normalize_embeddings=True)
        best = scores.argsort()[::-1][:TOP_K]
        if DEBUG:
            for i in best:
                print(f"   [scan {scores[i]:.2f}] {chunks[i][0]}: {chunks[i][1]}")

        # 2. Augment
        context = "\n\n".join(f"({chunks[i][0]}) {chunks[i][1]}" for i in best)
        prompt = (
            "You are JARVIS, a witty, concise assistant. Answer only from the context. "
            "If the answer is not there, say you don't have that in your records.\n\n"
            f"Context:\n{context}\n\nQuestion: {question}"
        )

        # 3. Generate
        answer(client, prompt)


if __name__ == "__main__":
    main()
