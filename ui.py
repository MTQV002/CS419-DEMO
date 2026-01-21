"""
Legal Retrieval UI - Streamlit Frontend
- Clean search interface
- Result cards with metadata and BM25 scores
"""

import streamlit as st
import requests

# ============ Configuration ============
API_URL = "http://localhost:8000"

# ============ Page Config ============
st.set_page_config(page_title="Truy xuất Văn bản Luật", layout="wide")

# ============ Custom CSS ============
st.markdown(
    """
<style>
    /* Main container styling */
    .main {
        padding: 1rem 2rem;
    }
    
    /* Header styling */
    .header-title {
        text-align: center;
        color: #1e3a5f;
        margin-bottom: 0.5rem;
    }
    
    .header-subtitle {
        text-align: center;
        color: #666;
        font-size: 1rem;
        margin-bottom: 2rem;
    }
    
    /* Result card styling */
    .result-card {
        background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);
        border-left: 4px solid #2e7d32;
        border-radius: 8px;
        padding: 1.2rem;
        margin-bottom: 1rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    .result-card-header {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        margin-bottom: 0.8rem;
    }
    
    .result-title {
        color: #1e3a5f;
        font-size: 1.1rem;
        font-weight: 600;
        margin: 0;
    }
    
    .result-article {
        color: #2e7d32;
        font-size: 1rem;
        font-weight: 500;
        margin: 0.3rem 0;
    }
    
    .result-chapter {
        color: #666;
        font-size: 0.85rem;
        margin: 0;
    }
    
    .result-content {
        background: white;
        border-radius: 6px;
        padding: 1rem;
        margin-top: 0.8rem;
        color: #333;
        font-size: 0.95rem;
        line-height: 1.6;
    }
    
    .result-meta {
        display: flex;
        gap: 1rem;
        margin-top: 0.8rem;
        flex-wrap: wrap;
    }
    
    .meta-badge {
        background: #e3f2fd;
        color: #1565c0;
        padding: 0.2rem 0.6rem;
        border-radius: 4px;
        font-size: 0.8rem;
    }
    
    .score-badge {
        background: #fff3e0;
        color: #e65100;
        padding: 0.3rem 0.8rem;
        border-radius: 12px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    
    .score-detail {
        color: #888;
        font-size: 0.75rem;
        margin-left: 0.5rem;
    }
    
    /* Search section */
    .search-section {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 12px;
        margin-bottom: 2rem;
    }
    
    /* Rank badge */
    .rank-badge {
        background: #2e7d32;
        color: white;
        width: 28px;
        height: 28px;
        border-radius: 50%;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-weight: 600;
        font-size: 0.9rem;
        margin-right: 0.8rem;
    }
</style>
""",
    unsafe_allow_html=True,
)


# ============ Helper Functions ============
def check_api_health():
    """Check if the API is available."""
    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        if response.status_code == 200:
            return response.json()
    except:
        return None


def search_documents(query: str, top_k: int = 5):
    """Call the search API."""
    try:
        response = requests.post(
            f"{API_URL}/search", json={"query": query, "top_k": top_k}, timeout=30
        )
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"API Error: {response.status_code} - {response.text}")
            return None
    except requests.exceptions.ConnectionError:
        st.error("❌ Không thể kết nối đến API. Vui lòng đảm bảo server đang chạy.")
        return None
    except Exception as e:
        st.error(f"Error: {e}")
        return None


def render_result_card(result: dict, rank: int):
    """Render a single result card with expandable content."""
    # Card header with score
    col1, col2 = st.columns([4, 1])
    with col1:
        st.markdown(
            f"""
        <div style="display:flex; align-items:center; gap:10px;">
            <span style="background:#2e7d32; color:white; width:28px; height:28px; border-radius:50%; 
                         display:inline-flex; align-items:center; justify-content:center; font-weight:600;">{rank}</span>
            <span style="color:#1e3a5f; font-size:1.1rem; font-weight:600;">{result['doc_name']}</span>
        </div>
        """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f"""
        <div style="text-align:right;">
            <span style="background:#fff3e0; color:#e65100; padding:4px 12px; border-radius:12px; font-weight:600;">
                {result['final_score']:.2f}
            </span>
        </div>
        """,
            unsafe_allow_html=True,
        )

    # Article title and chapter
    st.markdown(f"**📜 Điều {result['article_id']}. {result['article_title']}**")
    st.caption(f"{result['chapter']}")

    # Expandable content - click to view full text
    with st.expander("Xem nội dung đầy đủ"):
        st.markdown(result["page_content"])

    # Metadata badges
    st.markdown(
        f"""
    <div style="display:flex; gap:8px; flex-wrap:wrap; margin-bottom:1rem;">
        <span style="background:#e3f2fd; color:#1565c0; padding:2px 8px; border-radius:4px; font-size:0.8rem;">{result['short_name']}</span>
        <span style="background:#e3f2fd; color:#1565c0; padding:2px 8px; border-radius:4px; font-size:0.8rem;">{result['effective_date']}</span>
        <span style="background:#e8f5e9; color:#2e7d32; padding:2px 8px; border-radius:4px; font-size:0.8rem;">{result['status']}</span>
    </div>
    """,
        unsafe_allow_html=True,
    )

    st.divider()


# ============ Main App ============
def main():
    # Header
    st.markdown(
        '<h1 class="header-title">Hệ thống Truy xuất Văn bản Luật</h1>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="header-subtitle">Legal Retrieval System with BM25 Ranking</p>',
        unsafe_allow_html=True,
    )

    # API Status
    with st.sidebar:
        st.header("Trạng thái hệ thống")
        health = check_api_health()
        if health:
            st.success("API đang hoạt động")
            st.metric("Số văn bản", health.get("total_documents", 0))
        else:
            st.error("API không khả dụng")
            st.info("Chạy lệnh sau để khởi động API:")
            st.code(
                "cd /home/qv/Desktop/IR && uvicorn api:app --reload", language="bash"
            )

        st.divider()
        st.header("Cấu hình tìm kiếm")
        top_k = st.slider("Số kết quả hiển thị", min_value=1, max_value=20, value=5)

        st.divider()
        st.header("Thông tin")
        st.markdown("""
        **Cách hoạt động:**
        - Sử dụng thuật toán **BM25** để xếp hạng kết quả
        - Ưu tiên khớp **tiêu đề điều luật** (weight: 2.0)
        - Kết hợp với nội dung điều khoản (weight: 1.0)
        """)

    # Search Section
    st.markdown("### 🔍 Tìm kiếm")

    col1, col2 = st.columns([5, 1])
    with col1:
        query = st.text_input(
            "Nhập từ khóa tìm kiếm",
            placeholder="Ví dụ: hợp đồng lao động, thử việc, nghỉ phép...",
            label_visibility="collapsed",
        )
    with col2:
        search_button = st.button(
            "🔍 Tìm kiếm", type="primary", use_container_width=True
        )

    # Example queries
    st.markdown("**Gợi ý:** ", unsafe_allow_html=True)
    example_cols = st.columns(5)
    examples = [
        "hợp đồng lao động",
        "thử việc",
        "nghỉ thai sản",
        "lương tối thiểu",
        "sa thải",
    ]

    for i, example in enumerate(examples):
        with example_cols[i]:
            if st.button(example, key=f"example_{i}"):
                query = example
                search_button = True

    # Perform search
    if search_button and query:
        with st.spinner("Đang tìm kiếm..."):
            results = search_documents(query, top_k=top_k)

        if results:
            st.divider()

            # Query info
            col_q1, col_q2 = st.columns([3, 1])
            with col_q1:
                st.markdown(f"**Query:** `{results['query']}`")
                st.markdown(f"**Tokens:** `{', '.join(results['tokenized_query'])}`")
            with col_q2:
                st.metric("Kết quả", results["total_results"])

            st.divider()

            # Results
            if results["results"]:
                for result in results["results"]:
                    render_result_card(result, result["rank"])
            else:
                st.warning("Không tìm thấy kết quả phù hợp.")

    elif search_button and not query:
        st.warning("Vui lòng nhập từ khóa tìm kiếm.")


if __name__ == "__main__":
    main()
