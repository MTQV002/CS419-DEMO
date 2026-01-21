"""
Custom Weighted BM25 Engine for Vietnamese Legal Text Retrieval
- BM25 from scratch (no external libs)
- Weighted scoring: text + title fields
- Formula: final_score = 1.0 * score_text + 2.0 * score_title
"""

import math
from typing import List, Dict, Tuple, Any
from collections import Counter


class WeightedBM25:
    """
    Custom BM25 implementation with multi-field weighted scoring.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        """
        Initialize BM25 parameters.

        Args:
            k1: Term frequency saturation parameter (default: 1.5)
            b: Document length normalization parameter (default: 0.75)
        """
        self.k1 = k1
        self.b = b

        # Text field index
        self.text_corpus: List[List[str]] = []
        self.text_doc_lens: List[int] = []
        self.text_avgdl: float = 0.0
        self.text_df: Dict[str, int] = {}
        self.text_idf: Dict[str, float] = {}

        # Title field index
        self.title_corpus: List[List[str]] = []
        self.title_doc_lens: List[int] = []
        self.title_avgdl: float = 0.0
        self.title_df: Dict[str, int] = {}
        self.title_idf: Dict[str, float] = {}

        self.n_docs: int = 0

        # Original documents for retrieval
        self.documents: List[Dict[str, Any]] = []

    def _compute_df(self, corpus: List[List[str]]) -> Dict[str, int]:
        """Compute document frequency for each term."""
        df = Counter()
        for doc in corpus:
            for term in set(doc):
                df[term] += 1
        return dict(df)

    def _compute_idf(self, df: Dict[str, int], n_docs: int) -> Dict[str, float]:
        """
        Compute IDF using BM25 formula.
        IDF = log((N - df + 0.5) / (df + 0.5))
        """
        idf = {}
        for term, freq in df.items():
            idf[term] = math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1)
        return idf

    def fit(
        self,
        documents: List[Dict[str, Any]],
        text_tokens: List[List[str]],
        title_tokens: List[List[str]],
    ):
        """
        Build the BM25 index.

        Args:
            documents: Original document list (for retrieval)
            text_tokens: Tokenized text content for each document
            title_tokens: Tokenized title for each document
        """
        self.documents = documents
        self.n_docs = len(documents)

        # Index text field
        self.text_corpus = text_tokens
        self.text_doc_lens = [len(doc) for doc in text_tokens]
        self.text_avgdl = (
            sum(self.text_doc_lens) / self.n_docs if self.n_docs > 0 else 0
        )
        self.text_df = self._compute_df(text_tokens)
        self.text_idf = self._compute_idf(self.text_df, self.n_docs)

        # Index title field
        self.title_corpus = title_tokens
        self.title_doc_lens = [len(doc) for doc in title_tokens]
        self.title_avgdl = (
            sum(self.title_doc_lens) / self.n_docs if self.n_docs > 0 else 0
        )
        self.title_df = self._compute_df(title_tokens)
        self.title_idf = self._compute_idf(self.title_df, self.n_docs)

        print(f"BM25 index built: {self.n_docs} documents")
        print(
            f"  Text field: {len(self.text_df)} unique terms, avg doc len = {self.text_avgdl:.1f}"
        )
        print(
            f"  Title field: {len(self.title_df)} unique terms, avg doc len = {self.title_avgdl:.1f}"
        )

    def _bm25_score(
        self,
        query_tokens: List[str],
        doc_idx: int,
        corpus: List[List[str]],
        doc_lens: List[int],
        avgdl: float,
        idf: Dict[str, float],
    ) -> float:
        """
        Calculate BM25 score for a single document.

        BM25 formula:
        score = sum(IDF(q) * (f(q,D) * (k1 + 1)) / (f(q,D) + k1 * (1 - b + b * |D|/avgdl)))

        Args:
            query_tokens: Tokenized query
            doc_idx: Document index
            corpus: Tokenized corpus
            doc_lens: Document lengths
            avgdl: Average document length
            idf: IDF dictionary

        Returns:
            BM25 score
        """
        doc = corpus[doc_idx]
        doc_len = doc_lens[doc_idx]

        # Term frequency in document
        tf = Counter(doc)

        score = 0.0
        for term in query_tokens:
            if term not in idf:
                continue

            f = tf.get(term, 0)
            if f == 0:
                continue

            # BM25 formula
            numerator = f * (self.k1 + 1)
            denominator = (
                f + self.k1 * (1 - self.b + self.b * doc_len / avgdl)
                if avgdl > 0
                else f + self.k1
            )

            score += idf[term] * (numerator / denominator)

        return score

    def search(
        self,
        query_tokens: List[str],
        top_k: int = 5,
        text_weight: float = 1.0,
        title_weight: float = 2.0,
    ) -> List[Tuple[int, float, float, float, Dict[str, Any]]]:
        """
        Search for relevant documents.

        Args:
            query_tokens: Tokenized query
            top_k: Number of results to return
            text_weight: Weight for text field score
            title_weight: Weight for title field score

        Returns:
            List of tuples: (doc_idx, final_score, text_score, title_score, document)
        """
        if not query_tokens:
            return []

        results = []

        for idx in range(self.n_docs):
            # Score text field
            text_score = self._bm25_score(
                query_tokens,
                idx,
                self.text_corpus,
                self.text_doc_lens,
                self.text_avgdl,
                self.text_idf,
            )

            # Score title field
            title_score = self._bm25_score(
                query_tokens,
                idx,
                self.title_corpus,
                self.title_doc_lens,
                self.title_avgdl,
                self.title_idf,
            )

            # Weighted final score
            final_score = text_weight * text_score + title_weight * title_score

            if final_score > 0:
                results.append(
                    (idx, final_score, text_score, title_score, self.documents[idx])
                )

        # Sort by final score descending
        results.sort(key=lambda x: x[1], reverse=True)

        return results[:top_k]


if __name__ == "__main__":
    # Quick test
    bm25 = WeightedBM25()

    # Sample documents
    docs = [
        {
            "page_content": "Điều 1. Phạm vi điều chỉnh của Bộ luật Lao động",
            "metadata": {"article_title": "Phạm vi điều chỉnh"},
        },
        {
            "page_content": "Điều 2. Đối tượng áp dụng lao động",
            "metadata": {"article_title": "Đối tượng áp dụng"},
        },
        {
            "page_content": "Điều 13. Hợp đồng lao động là sự thỏa thuận",
            "metadata": {"article_title": "Hợp đồng lao động"},
        },
    ]

    # Simple tokenization for testing
    text_tokens = [d["page_content"].lower().split() for d in docs]
    title_tokens = [d["metadata"]["article_title"].lower().split() for d in docs]

    bm25.fit(docs, text_tokens, title_tokens)

    # Search
    query = ["hợp", "đồng", "lao", "động"]
    results = bm25.search(query, top_k=3)

    print("\nSearch results for 'hợp đồng lao động':")
    for idx, final, text_s, title_s, doc in results:
        print(
            f"  [{idx}] Score: {final:.3f} (text: {text_s:.3f}, title: {title_s:.3f})"
        )
        print(f"       {doc['metadata']['article_title']}")
