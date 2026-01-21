import ir_datasets
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import re
import math
import numpy as np
from collections import defaultdict, Counter
from tqdm import tqdm

# --- CÀI ĐẶT MÔI TRƯỜNG ---
try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords")


# =============================================================================
# 1. BỘ XỬ LÝ VĂN BẢN (Cho phép bật/tắt Stemming để so sánh)
# =============================================================================
class TextProcessor:
    def __init__(self, use_stemming=True):
        self.stop_words = set(stopwords.words("english"))
        self.stemmer = PorterStemmer()
        self.use_stemming = use_stemming
        self.token_pattern = re.compile(r"[a-z0-9]+")  # Bắt cả số và chữ

    def process(self, text):
        if not text:
            return []
        tokens = self.token_pattern.findall(text.lower())
        results = []
        for t in tokens:
            if t not in self.stop_words and len(t) >= 1:
                # Logic: Nếu bật stemming thì stem, không thì giữ nguyên
                if self.use_stemming:
                    results.append(self.stemmer.stem(t))
                else:
                    results.append(t)
        return results


# =============================================================================
# 2. CORE BM25 & INDEXER
# =============================================================================
class BM25System:
    def __init__(self, use_stemming=True):
        self.processor = TextProcessor(use_stemming)
        self.inverted_index = defaultdict(list)
        self.doc_lengths = {}
        self.doc_tokens = {}  # Cache lại để tính TF nhanh
        self.avg_doc_len = 0
        self.total_docs = 0
        self.idf = {}
        self.k1 = 1.2
        self.b = 0.75

    def index(self):
        print(
            f"\n⚙️ Đang Index (Stemming={'BẬT' if self.processor.use_stemming else 'TẮT'})..."
        )
        dataset = ir_datasets.load("cranfield")
        total_len = 0

        for doc in tqdm(dataset.docs_iter(), desc="Indexing"):
            doc_id = str(doc.doc_id)
            # Gộp Title + Text + Author (Công thức mạnh nhất)
            content = f"{doc.title} {doc.text} {doc.author}"

            tokens = self.processor.process(content)
            self.doc_tokens[doc_id] = tokens
            length = len(tokens)
            self.doc_lengths[doc_id] = length
            total_len += length

            # Xây dựng Index
            for term in set(tokens):
                self.inverted_index[term].append(doc_id)

        self.total_docs = len(self.doc_lengths)
        if self.total_docs > 0:
            self.avg_doc_len = total_len / self.total_docs

        # Tính trước IDF
        for term, doc_list in self.inverted_index.items():
            df = len(doc_list)
            # Công thức IDF chuẩn Lucene/BM25
            self.idf[term] = math.log(1 + (self.total_docs - df + 0.5) / (df + 0.5))

    def search(self, query, top_k=1000):
        query_terms = self.processor.process(query)
        scores = defaultdict(float)

        for term in query_terms:
            if term not in self.inverted_index:
                continue
            idf_val = self.idf[term]

            for doc_id in self.inverted_index[term]:
                # Tính TF
                tf = self.doc_tokens[doc_id].count(term)

                doc_len = self.doc_lengths[doc_id]
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (
                    1 - self.b + self.b * (doc_len / self.avg_doc_len)
                )
                scores[doc_id] += idf_val * numerator / denominator

        return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]


# =============================================================================
# 3. HÀM ĐÁNH GIÁ ĐA NĂNG (Thử mọi cấu hình)
# =============================================================================
def evaluate_scenarios(system):
    dataset = ir_datasets.load("cranfield")
    queries = {str(q.query_id): q.text for q in dataset.queries_iter()}
    qrels = defaultdict(dict)
    for rel in dataset.qrels_iter():
        qrels[str(rel.query_id)][str(rel.doc_id)] = rel.relevance

    # Các kịch bản Relevance (Quan trọng nhất)
    scenarios = {
        "Scenario A (Lấy 1,2,3,4)": lambda r: r > 0,
        "Scenario B (Lấy 1,2,3)  ": lambda r: 0 < r <= 3,  # Chuẩn thường gặp
        "Scenario C (Lấy 1,2)    ": lambda r: 0 < r <= 2,
        "Scenario D (Chỉ lấy 1)  ": lambda r: r == 1,
    }

    print(f"\n📊 KẾT QUẢ ĐÁNH GIÁ (MAP Scores):")
    print("-" * 60)

    # Cache kết quả search để đỡ chạy lại nhiều lần
    cached_results = {}
    print("🚀 Đang chạy Search cho toàn bộ queries...")
    for qid, qtext in tqdm(queries.items()):
        cached_results[qid] = system.search(qtext, top_k=1000)

    # Tính điểm cho từng kịch bản
    for name, condition in scenarios.items():
        aps = []
        for qid in queries:
            if qid not in qrels:
                continue

            # Lọc doc đúng theo kịch bản hiện tại
            relevant_docs = {d for d, r in qrels[qid].items() if condition(r)}
            if not relevant_docs:
                continue

            # Tính AP
            retrieved = [doc_id for doc_id, _ in cached_results[qid]]
            hits, score = 0, 0.0
            for i, doc_id in enumerate(retrieved, 1):
                if doc_id in relevant_docs:
                    hits += 1
                    score += hits / i
            aps.append(score / len(relevant_docs))

        map_score = np.mean(aps)
        print(f"   👉 {name}: MAP = {map_score:.4f}")
        if map_score > 0.40:
            print(f"      🎉 TÌM THẤY SOTA! ({map_score:.4f})")


# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    print("=== CHẨN ĐOÁN HỆ THỐNG CRANFIELD ===")

    # 1. Chạy thử KHÔNG Stemming
    print("\n[TEST 1] Chạy BM25 KHÔNG Stemming (Kỳ vọng ~0.32)")
    sys_no_stem = BM25System(use_stemming=False)
    sys_no_stem.index()
    evaluate_scenarios(sys_no_stem)  # Sẽ in ra ~0.32 ở Scenario B

    # 2. Chạy thử CÓ Stemming
    print("\n" + "=" * 60)
    print("[TEST 2] Chạy BM25 CÓ Stemming (Kỳ vọng ~0.43)")
    sys_stem = BM25System(use_stemming=True)
    sys_stem.index()
    evaluate_scenarios(sys_stem)
