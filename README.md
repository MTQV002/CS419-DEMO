# Legal Retrieval System - Hệ thống Truy xuất Văn bản Luật

Hệ thống demo truy xuất văn bản Luật Việt Nam sử dụng thuật toán **BM25** với trọng số tùy biến.

## 📋 Mục lục
- [Kiến trúc hệ thống](#kiến-trúc-hệ-thống)
- [Cấu trúc dự án](#cấu-trúc-dự-án)
- [Cài đặt](#cài-đặt)
- [Chạy hệ thống](#chạy-hệ-thống)
- [API Documentation](#api-documentation)
- [Thuật toán](#thuật-toán)

---

## 🏗️ Kiến trúc hệ thống

![Legal Retrieval System Architecture](./architecture.png)

---

## 📁 Cấu trúc dự án

```
IR/
├── data/
│   └── legal_decrees.json    # Dữ liệu văn bản luật (pre-chunked)
├── nlp_processor.py          # Module xử lý NLP tiếng Việt
├── bm25_engine.py            # Custom Weighted BM25 algorithm
├── api.py                    # FastAPI Backend
├── ui.py                     # Streamlit Frontend
├── requirements.txt          # Dependencies
└── README.md                 # Documentation
```

### Chi tiết các module:

| File | Mô tả |
|------|-------|
| `nlp_processor.py` | VnCoreNLP word segmentation, compound words handling |
| `bm25_engine.py` | Custom BM25 với weighted scoring (text + title) |
| `api.py` | FastAPI server, tự động index lúc startup |
| `ui.py` | Giao diện Streamlit với search bar và result cards |

---

## ⚙️ Cài đặt

### 1. Tạo môi trường conda
```bash
conda create -n IR python=3.11 -y
conda activate IR
```

### 2. Cài đặt dependencies
```bash
cd /path/to/IR
pip install -r requirements.txt
```

### 3. Cài VnCoreNLP (đã bao gồm trong project)
```bash
# VnCoreNLP model đã được download sẵn vào thư mục /vncorenlp
# Tự động load khi khởi động server
```

---

## Chạy hệ thống

### Terminal 1 - Backend API
```bash
conda activate IR
cd /home/qv/Desktop/IR
33```

### Terminal 2 - Frontend UI
```bash
conda activate IR
cd /home/qv/Desktop/IR
streamlit run ui.py
```

### Truy cập:
- **API**: http://localhost:8000
- **API Docs**: http://localhost:8000/docs
- **UI**: http://localhost:8501

---

## API Documentation

### Health Check
```bash
GET /health
```
Response:
```json
{
  "status": "healthy",
  "nlp_ready": true,
  "bm25_ready": true,
  "total_documents": 706
}
```

### Search
```bash
POST /search
Content-Type: application/json

{
  "query": "hợp đồng lao động",
  "top_k": 5
}
```

Response:
```json
{
  "query": "hợp đồng lao động",
  "tokenized_query": ["hợp_đồng", "lao_động"],
  "total_results": 5,
  "results": [
    {
      "rank": 1,
      "final_score": 9.58,
      "text_score": 1.73,
      "title_score": 3.93,
      "doc_name": "Bộ luật Lao động",
      "article_id": "13",
      "article_title": "Hợp đồng lao động",
      "page_content": "...",
      "effective_date": "01/01/2021",
      "status": "còn hiệu lực"
    }
  ]
}
```

---

## Thuật toán

### BM25 Formula

```
score(q, D) = Σ IDF(qi) × (f(qi,D) × (k1 + 1)) / (f(qi,D) + k1 × (1 - b + b × |D|/avgdl))
```

Với:
- `IDF(qi) = log((N - df + 0.5) / (df + 0.5) + 1)`
- `k1 = 1.5` (term frequency saturation)
- `b = 0.75` (document length normalization)

### Weighted Scoring

```
Final Score = 1.0 × score_text + 2.0 × score_title
```
333→ **Ưu tiên cao cho việc khớp trúng tên Điều luật**

### No Stopword Filtering

Hệ thống **không sử dụng stopwords** - BM25's IDF tự động giảm trọng số của từ xuất hiện nhiều, giúp bảo toàn các từ quan trọng trong domain pháp luật.

---

## Dữ liệu

File `legal_decrees.json` chứa ~700 điều luật đã được chunk sẵn với cấu trúc:

```json
{
  "page_content": "[Bộ luật Lao động]\n[Chương I...]\nĐiều 1. ...",
  "metadata": {
    "doc_type": "luật",
    "doc_number": "45/2019/QH14",
    "doc_name": "Bộ luật Lao động",
    "short_name": "BLLĐ",
    "chapter": "Chương I. NHỮNG QUY ĐỊNH CHUNG",
    "article_id": "1",
    "article_title": "Phạm vi điều chỉnh",
    "effective_date": "01/01/2021",
    "status": "còn hiệu lực"
  }
}
```

---

##  Ví dụ truy vấn

| Query | Kỳ vọng |
|-------|---------|
| `hợp đồng lao động` | Điều 13-48 về HĐLĐ |
| `thử việc` | Điều 24-27 về thử việc |
| `nghỉ thai sản` | Điều về chế độ thai sản |
| `lương tối thiểu` | Nghị định 293 về lương vùng |
| `sa thải` | Điều về xử lý kỷ luật |

---

##  Tác giả

Nhóm 7