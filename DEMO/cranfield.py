import ir_datasets
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import re
import math
import numpy as np
from collections import defaultdict, Counter
from tqdm import tqdm
import time

# Tải dữ liệu NLTK cần thiết
try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords")


# =============================================================================
# 1. TEXT PROCESSOR (Cấu hình chuẩn SOTA)
# =============================================================================
class TextProcessor:
    def __init__(self):
        # Stopwords chuẩn tiếng Anh
        self.stop_words = set(stopwords.words("english"))
        self.stemmer = PorterStemmer()

        # QUAN TRỌNG: Regex bắt cả chữ VÀ số (để giữ Mach 2, F-104...)
        self.token_pattern = re.compile(r"[a-z0-9]+")

    def process(self, text):
        if not text:
            return []

        # 1. Tokenization (Lowercase + Regex)
        tokens = self.token_pattern.findall(text.lower())

        results = []
        for t in tokens:
            # QUAN TRỌNG: min_len=1 để giữ lại các ký hiệu đơn (m, t, x, 1, 2...)
            # Nếu lọc min_len=2 sẽ mất số liệu quan trọng của Cranfield
            if t not in self.stop_words and len(t) >= 1:
                stemmed = self.stemmer.stem(t)
                results.append(stemmed)
        return results


# =============================================================================
# 2. INDEXER (Lõi dữ liệu)
# =============================================================================
class Indexer:
    def __init__(self, processor):
        self.processor = processor
        self.docs = {}  # Lưu nội dung gốc
        self.doc_tokens = {}  # Lưu tokens đã xử lý

        # Cấu trúc Inverted Index
        self.inverted_index = defaultdict(list)  # term -> [doc_id, ...]
        self.doc_freq = Counter()  # term -> số doc chứa term

        # Thống kê cho BM25
        self.doc_lengths = {}  # doc_id -> độ dài (số token)
        self.avg_doc_len = 0
        self.total_docs = 0

    def load_data(self):
        print("📥 Đang tải và Index dữ liệu Cranfield (Title + Text)...")
        dataset = ir_datasets.load("cranfield")

        total_length = 0

        # Duyệt qua từng văn bản
        for doc in tqdm(dataset.docs_iter(), desc="Indexing"):
            doc_id = str(doc.doc_id)

            # QUAN TRỌNG: Gộp Title và Text.
            # Title chứa từ khóa cực kỳ quan trọng.
            title = doc.title if doc.title else ""
            text = doc.text if doc.text else ""
            full_text = f"{title} {text}"

            self.docs[doc_id] = full_text

            # Xử lý văn bản
            tokens = self.processor.process(full_text)
            self.doc_tokens[doc_id] = tokens

            # Tính độ dài
            length = len(tokens)
            self.doc_lengths[doc_id] = length
            total_length += length

            # Xây dựng Index
            # Dùng set để mỗi từ chỉ đếm 1 lần cho DF (Document Frequency)
            unique_tokens = set(tokens)
            for term in unique_tokens:
                self.doc_freq[term] += 1
                self.inverted_index[term].append(doc_id)

        self.total_docs = len(self.docs)
        if self.total_docs > 0:
            self.avg_doc_len = total_length / self.total_docs

        print(f"✅ Đã index xong {self.total_docs} tài liệu.")
        print(f"📊 Độ dài trung bình (Avg DL): {self.avg_doc_len:.2f}")

    def get_queries(self):
        dataset = ir_datasets.load("cranfield")
        return {str(q.query_id): q.text for q in dataset.queries_iter()}

    def get_qrels(self):
        dataset = ir_datasets.load("cranfield")
        qrels = defaultdict(dict)
        for rel in dataset.qrels_iter():
            qrels[str(rel.query_id)][str(rel.doc_id)] = rel.relevance
        return qrels


# =============================================================================
# 3. BM25 MODEL (Thuật toán chính)
# =============================================================================
class BM25Model:
    def __init__(self, indexer, k1=1.2, b=0.75):
        self.idx = indexer
        self.k1 = k1
        self.b = b
        self.idf = {}
        self.calculate_idf()

    def calculate_idf(self):
        # Công thức IDF chuẩn của BM25 (Probabilistic IDF)
        N = self.idx.total_docs
        for term, freq in self.idx.doc_freq.items():
            # idf = log( (N - n + 0.5) / (n + 0.5) + 1 )
            self.idf[term] = math.log((N - freq + 0.5) / (freq + 0.5) + 1)

    def search(self, query_text, top_k=1000):
        # Xử lý query y hệt như xử lý văn bản
        query_terms = self.idx.processor.process(query_text)

        scores = defaultdict(float)

        # Chỉ tính toán trên những doc chứa từ khóa (Optimization)
        for term in query_terms:
            if term not in self.idx.inverted_index:
                continue

            idf_val = self.idf[term]
            posting_list = self.idx.inverted_index[term]

            for doc_id in posting_list:
                # Tính TF trong doc này
                # (Lưu ý: Để tối ưu tốc độ, ta đếm lại TF ở đây hoặc có thể lưu sẵn trong index)
                # Với tập dữ liệu nhỏ như Cranfield, đếm trực tiếp vẫn nhanh.
                doc_tokens = self.idx.doc_tokens[doc_id]
                f_td = doc_tokens.count(term)

                doc_len = self.idx.doc_lengths[doc_id]
                avg_len = self.idx.avg_doc_len

                # Công thức BM25
                numerator = f_td * (self.k1 + 1)
                denominator = f_td + self.k1 * (
                    1 - self.b + self.b * (doc_len / avg_len)
                )

                scores[doc_id] += idf_val * (numerator / denominator)

        # Sắp xếp giảm dần theo điểm
        sorted_results = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_results[:top_k]


# =============================================================================
# 4. EVALUATOR (Đánh giá chuẩn)
# =============================================================================
def run_benchmark(model):
    print("\n🚀 Bắt đầu đánh giá (Evaluation)...")
    queries = model.idx.get_queries()
    qrels = model.idx.get_qrels()

    aps = []  # Average Precisions
    ps_10 = []
    rs_10 = []

    # Duyệt qua toàn bộ 225 câu truy vấn
    for qid, qtext in tqdm(queries.items(), desc="Running Queries"):
        if qid not in qrels:
            continue

        # Lấy tập văn bản đúng (relevance > 0)
        relevant_docs = {d for d, r in qrels[qid].items() if 0 < r <= 3}
        if not relevant_docs:
            continue

        # Search Top 1000 (Chuẩn để tính3 MAP)
        results = model.search(qtext, top_k=1000)
        retrieved_ids = [doc_id for doc_id, _ in results]

        # --- Tính P@10 và R@10 ---
        top_10 = retrieved_ids[:10]
        hits_10 = sum(1 for d in top_10 if d in relevant_docs)
        ps_10.append(hits_10 / 10.0)
        rs_10.append(hits_10 / len(relevant_docs))

        # --- Tính AP (Average Precision) ---
        score = 0.0
        hits = 0
        for i, doc_id in enumerate(retrieved_ids, 1):
            if doc_id in relevant_docs:
                hits += 1
                score += hits / i

        aps.append(score / len(relevant_docs))

    # Kết quả cuối cùng
    map_score = np.mean(aps)
    p10_score = np.mean(ps_10)
    r10_score = np.mean(rs_10)

    print("\n" + "=" * 50)
    print(f"KẾT QUẢ CUỐI CÙNG (Cranfield Dataset)")
    print("=" * 50)
    print(f"Algorithm : BM25 (k1={model.k1}, b={model.b})")
    print(f"Processing: Alphanumeric + Stemming + Stopwords")
    print("-" * 50)
    print(f"✅ MAP      : {map_score:.4f}  (Mục tiêu: > 0.41)")
    print(f"   P@10     : {p10_score:.4f}")
    print(f"   R@10     : {r10_score:.4f}")
    print("=" * 50)


# =============================================================================
# MAIN (Chạy chương trình)
# =============================================================================
if __name__ == "__main__":
    start_time = time.time()

    # 1. Khởi tạo
    processor = TextProcessor()
    indexer = Indexer(processor)

    # 2. Load dữ liệu
    indexer.load_data()

    # 3. Tạo Model (Tham số chuẩn Cranfield)
    bm25 = BM25Model(indexer, k1=1.2, b=0.75)

    # 4. Chạy đánh giá
    run_benchmark(bm25)

    print(f"\nTổng thời gian chạy: {time.time() - start_time:.2f} giây")
