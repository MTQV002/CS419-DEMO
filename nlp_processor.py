"""
NLP Processor for Vietnamese Legal Text Retrieval
- VnCoreNLP word segmentation (py_vncorenlp)
- Statistical stopword detection (>50% doc frequency)
- Text cleaning for JSON escape characters
"""

import re
from typing import List, Set, Dict
from collections import Counter
import os

# Try to import py_vncorenlp
VNCORENLP_AVAILABLE = False
vncorenlp_model = None

try:
    import py_vncorenlp

    VNCORENLP_AVAILABLE = True
except ImportError:
    print("Warning: py_vncorenlp not installed. Using simple tokenization.")


class VietnameseNLPProcessor:
    """Vietnamese NLP Processor with VnCoreNLP support"""

    def __init__(self, vncorenlp_path: str = None):
        """
        Initialize the NLP processor.

        Args:
            vncorenlp_path: Path to VnCoreNLP directory. If None, auto-detect.
        """
        self.annotator = None
        self.stopwords: Set[str] = set()

        # Common Vietnamese stopwords (basic set)
        self.basic_stopwords = {
            "và",
            "của",
            "là",
            "có",
            "được",
            "trong",
            "này",
            "cho",
            "các",
            "để",
            "theo",
            "về",
            "với",
            "đến",
            "từ",
            "không",
            "những",
            "một",
            "hoặc",
            "tại",
            "như",
            "khi",
            "đã",
            "sẽ",
            "thì",
            "do",
            "nếu",
            "bởi",
            "cũng",
            "nhưng",
            "mà",
            "đó",
            "việc",
            "nào",
            "còn",
            "lại",
            "đây",
            "sau",
            "trên",
            "qua",
            "vào",
            "ra",
            "lên",
            "xuống",
            "trước",
            "nên",
            "vì",
            "tuy",
            "thế",
            "rằng",
            "ai",
            "gì",
            "sao",
            "bị",
        }

        # Auto-detect VnCoreNLP path
        if vncorenlp_path is None:
            # Try default location in project
            default_path = os.path.join(os.path.dirname(__file__), "vncorenlp")
            if os.path.exists(default_path):
                vncorenlp_path = default_path

        # Try to initialize VnCoreNLP
        if vncorenlp_path and VNCORENLP_AVAILABLE and os.path.exists(vncorenlp_path):
            try:
                self.annotator = py_vncorenlp.VnCoreNLP(save_dir=vncorenlp_path)
                print(f"VnCoreNLP initialized from: {vncorenlp_path}")
            except Exception as e:
                print(f"Failed to initialize VnCoreNLP: {e}")
                self.annotator = None
        else:
            print("VnCoreNLP not available. Using simple tokenization.")

    def clean_text(self, text: str) -> str:
        """
        Clean text from JSON escape characters and special formatting.

        Args:
            text: Raw text from JSON

        Returns:
            Cleaned text
        """
        if not text:
            return ""

        # Remove JSON escape sequences
        text = text.replace("\\n", " ")
        text = text.replace("\\t", " ")
        text = text.replace("\\r", " ")
        text = text.replace('\\"', '"')

        # Remove special brackets often used in legal text headers
        text = re.sub(r"\[([^\]]+)\]", r"\1", text)  # [content] -> content

        # Normalize whitespace
        text = re.sub(r"\s+", " ", text)

        # Remove special characters but keep Vietnamese diacritics
        text = re.sub(
            r"[^\w\sàáảãạăắằẳẵặâấầẩẫậđèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵ.,;:?!()-]",
            " ",
            text,
            flags=re.IGNORECASE,
        )

        return text.strip()

    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize Vietnamese text using VnCoreNLP or simple tokenization.

        Args:
            text: Text to tokenize

        Returns:
            List of tokens (words)
        """
        if not text:
            return []

        # Clean the text first
        text = self.clean_text(text)

        if self.annotator:
            try:
                # Use VnCoreNLP word segmentation
                # py_vncorenlp.word_segment returns list of segmented sentences
                segmented = self.annotator.word_segment(text)
                tokens = []
                for sentence in segmented:
                    # Split by space, keep compound words with underscore
                    for token in sentence.split():
                        # Keep underscore to preserve compound words like "hợp_đồng"
                        tokens.append(token.lower())
                return tokens
            except Exception as e:
                print(f"VnCoreNLP tokenization failed: {e}")

        # Fallback: simple whitespace tokenization with lowercasing
        tokens = text.lower().split()
        # Remove punctuation from tokens
        tokens = [re.sub(r'[.,;:?!()"-]', "", t) for t in tokens]
        # Filter empty tokens
        tokens = [t for t in tokens if t and len(t) > 1]

        return tokens

    def compute_document_frequency(self, documents: List[List[str]]) -> Dict[str, int]:
        """
        Compute document frequency for each term.

        Args:
            documents: List of tokenized documents

        Returns:
            Dictionary mapping term to document frequency
        """
        df = Counter()
        for doc in documents:
            # Count unique terms in each document
            unique_terms = set(doc)
            for term in unique_terms:
                df[term] += 1
        return dict(df)

    def build_statistical_stopwords(
        self, documents: List[List[str]], threshold: float = 0.5
    ) -> Set[str]:
        """
        Build stopword list based on document frequency.
        Words appearing in more than threshold% of documents are considered stopwords.

        Args:
            documents: List of tokenized documents
            threshold: Document frequency threshold (0.5 = 50%)

        Returns:
            Set of stopwords
        """
        if not documents:
            return self.basic_stopwords

        n_docs = len(documents)
        df = self.compute_document_frequency(documents)

        # Words appearing in more than threshold% of documents
        statistical_stopwords = {
            term for term, freq in df.items() if freq / n_docs > threshold
        }

        # Combine with basic stopwords
        self.stopwords = self.basic_stopwords | statistical_stopwords

        print(
            f"Total stopwords: {len(self.stopwords)} (basic: {len(self.basic_stopwords)}, statistical: {len(statistical_stopwords)})"
        )

        return self.stopwords

    def remove_stopwords(self, tokens: List[str]) -> List[str]:
        """
        Remove stopwords from token list.

        Args:
            tokens: List of tokens

        Returns:
            Filtered token list
        """
        return [t for t in tokens if t not in self.stopwords and len(t) > 1]

    def process(self, text: str, remove_stops: bool = True) -> List[str]:
        """
        Full processing pipeline: clean -> tokenize -> remove stopwords.

        Args:
            text: Raw text
            remove_stops: Whether to remove stopwords

        Returns:
            Processed token list
        """
        tokens = self.tokenize(text)
        if remove_stops:
            tokens = self.remove_stopwords(tokens)
        return tokens

    def close(self):
        """Close VnCoreNLP annotator to free resources."""
        if self.annotator:
            self.annotator.close()


if __name__ == "__main__":
    # Quick test
    processor = VietnameseNLPProcessor()

    test_text = "[Bộ luật Lao động]\n[Chương I. NHỮNG QUY ĐỊNH CHUNG]\nĐiều 1. Phạm vi điều chỉnh"
    tokens = processor.tokenize(test_text)
    print(f"Tokens: {tokens}")

    # Test with sample documents
    docs = [
        processor.tokenize("Điều 1. Phạm vi điều chỉnh của Bộ luật Lao động"),
        processor.tokenize("Điều 2. Đối tượng áp dụng của Bộ luật Lao động"),
        processor.tokenize("Điều 3. Giải thích từ ngữ trong Bộ luật này"),
    ]

    stopwords = processor.build_statistical_stopwords(docs, threshold=0.5)
    print(f"Statistical stopwords from sample: {stopwords}")
