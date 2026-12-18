"""
Retrieval-Augmented Generation (RAG) over the faculty's official PDFs.

Drop PDFs (course structure, fee schedule, handbook...) into data/documents/.

1. Indexing   - every PDF page's text is extracted with pypdf and indexed with
                TF-IDF (word + character n-grams).
2. Retrieval  - the question is expanded with a BM<->EN glossary, then the most
                similar pages are found with cosine similarity.
3. Generation - ONLY those pages (as real PDF pages, so tables keep their
                layout) are sent to Gemini, which answers in the student's
                language and cites the document and page.
4. Guardrail  - if retrieval finds nothing relevant, Gemini is not called; if
                Gemini can't find the answer in the pages it replies NOT_FOUND
                and the app falls back to the written answer.
"""

import io
import re
from pathlib import Path

from google.genai import types
from pypdf import PdfReader, PdfWriter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import FeatureUnion

from language import LANG_NAMES, expand_query

DOCS_DIR = Path(__file__).parent / "data" / "documents"
TOP_K = 4                 # pages sent to the LLM
MIN_SIMILARITY = 0.12     # below this, nothing relevant -> no LLM call
RELATIVE_CUTOFF = 0.4     # also drop pages much weaker than the best match
SCANNED_MAX_PAGES = 15    # image-only PDFs this small are sent whole
NOT_FOUND = "NOT_FOUND"

RAG_SYSTEM = """You answer questions from new students about their university faculty.
You are given pages from the faculty's official documents.
Rules:
- Use ONLY information in the given pages. Never guess or add outside knowledge.
- If the pages do not contain the answer, reply with exactly: NOT_FOUND
- Answer in {language}, even if the document is in another language.
- Be concise. Use bullet points or a small table for lists of subjects or fees.
- End with the source in this form: (Source: <file name>, p. <page>)"""


class DocumentLibrary:
    def __init__(self, folder=DOCS_DIR):
        self.folder = Path(folder)
        self.files = {}      # name -> bytes
        self.page_counts = {}
        self.pages = []      # [{"doc", "page", "text"}]
        self.scanned = []    # PDFs with no extractable text
        self._load()

    def _load(self):
        for path in sorted(self.folder.glob("*.pdf")):
            data = path.read_bytes()
            try:
                reader = PdfReader(io.BytesIO(data))
            except Exception:
                continue  # skip broken PDFs
            self.files[path.name] = data
            self.page_counts[path.name] = len(reader.pages)
            doc_text = 0
            for i, page in enumerate(reader.pages, start=1):
                text = re.sub(r"\s+", " ", page.extract_text() or "").strip()
                doc_text += len(text)
                if text:
                    self.pages.append({"doc": path.name, "page": i, "text": text})
            if doc_text < 50:
                self.scanned.append(path.name)

        self.vectorizer = None
        if self.pages:
            self.vectorizer = FeatureUnion([
                ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                         sublinear_tf=True)),
            ])
            self.matrix = self.vectorizer.fit_transform(
                [f"{p['doc']} {p['text']}".lower() for p in self.pages])

    def __len__(self):
        return len(self.files)

    def search(self, question, k=TOP_K):
        """Return the k most similar pages as (doc, page, score)."""
        if self.vectorizer is None:
            return []
        q = self.vectorizer.transform([expand_query(question).lower()])
        scores = cosine_similarity(q, self.matrix)[0]
        best = scores.argsort()[::-1][:k]
        return [(self.pages[i]["doc"], self.pages[i]["page"], float(scores[i]))
                for i in best]

    def extract_pages(self, doc, page_numbers):
        """Build a small PDF containing only the selected pages."""
        reader = PdfReader(io.BytesIO(self.files[doc]))
        writer = PdfWriter()
        for n in page_numbers:
            writer.add_page(reader.pages[n - 1])
        buf = io.BytesIO()
        writer.write(buf)
        return buf.getvalue()


class DocumentQA:
    def __init__(self, library: DocumentLibrary, llm):
        self.library = library
        self.llm = llm  # PosterReader instance (shares the Gemini client)

    def select_pages(self, question):
        hits = self.library.search(question)
        best = hits[0][2] if hits else 0
        hits = [h for h in hits
                if h[2] >= MIN_SIMILARITY and h[2] >= RELATIVE_CUTOFF * best]
        chosen = {}
        for doc, page, _ in hits:
            chosen.setdefault(doc, []).append(page)
        for doc in self.library.scanned:  # image-only PDFs: no text to search
            if self.library.page_counts[doc] <= SCANNED_MAX_PAGES:
                chosen[doc] = list(range(1, self.library.page_counts[doc] + 1))
        return {doc: sorted(pages) for doc, pages in chosen.items()}

    def answer(self, question, lang="en"):
        """Return {"answer", "sources"} or None when the documents don't help."""
        chosen = self.select_pages(question)
        if not chosen:
            return None

        parts = []
        for doc, pages in chosen.items():
            parts.append(types.Part.from_text(
                text=f"The next file contains pages {', '.join(map(str, pages))} "
                     f"of '{doc}', in that order."))
            parts.append(types.Part.from_bytes(
                data=self.library.extract_pages(doc, pages),
                mime_type="application/pdf"))
        parts.append(types.Part.from_text(text=f"Question: {question}"))

        resp = self.llm.generate(
            [types.Content(role="user", parts=parts)],
            types.GenerateContentConfig(
                temperature=0.1,
                system_instruction=RAG_SYSTEM.format(language=LANG_NAMES[lang])))
        text = (resp.text or "").strip()
        if not text or NOT_FOUND in text[:20]:
            return None
        sources = [f"{doc} (p. {', '.join(map(str, pages))})"
                   for doc, pages in chosen.items()]
        return {"answer": text, "sources": sources}
