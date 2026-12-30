
import re
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


KNOWLEDGE_FOLDER = Path(__file__).parent / "knowledge"


def load_knowledge_chunks():

    chunks = []

    for file_path in KNOWLEDGE_FOLDER.glob("*.txt"):

        content = file_path.read_text(encoding="utf-8")

        # Split document into sentences
        sentences = re.split(r'(?<=[.!?])\s+', content)

        # Group sentences into small chunks
        for i in range(0, len(sentences), 3):

            chunk = " ".join(sentences[i:i + 3]).strip()

            if len(chunk) > 30:
                chunks.append({
                    "content": chunk,
                    "filename": file_path.name
                })

    return chunks


def retrieve_information(question):

    chunks = load_knowledge_chunks()

    if not chunks:
        return None

    documents = [item["content"] for item in chunks]

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words="english"
    )

    document_vectors = vectorizer.fit_transform(documents)

    question_vector = vectorizer.transform([question])

    similarities = cosine_similarity(
        question_vector,
        document_vectors
    )[0]

    best_index = similarities.argmax()
    best_score = similarities[best_index]

    if best_score < 0.10:
        return None

    return {
        "content": chunks[best_index]["content"],
        "filename": chunks[best_index]["filename"],
        "similarity": float(best_score)
    }
