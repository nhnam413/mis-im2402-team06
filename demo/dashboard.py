"""Jollibee dashboard: MySQL-backed admin and transparent statistics."""
import uuid
import json
from collections import Counter

import pandas as pd
import streamlit as st
from src import database_service as db

st.set_page_config(page_title="Jollibee | Dashboard", page_icon="📊", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.7rem; max-width: 1360px;}
h1 {color: #ad1421; letter-spacing: -.02em;}
[data-testid="stMetric"] {padding: 12px 15px; background: #fff7f5;
  border: 1px solid #f4d9d6; border-radius: 14px;}
[data-testid="stMetricValue"] {font-weight: 750;}
</style>
""", unsafe_allow_html=True)
st.title("📊 Jollibee – Dashboard quản lý")
st.caption("Demo T13 | Số liệu đọc từ MySQL. Chỉ dùng dữ liệu thử nghiệm, không nhập thông tin cá nhân thật.")

try:
    db.setup()
    imported = db.import_if_empty()
    if imported:
        st.info(f"Đã nhập {imported} bản ghi từ JSONL vào MySQL (lần khởi tạo đầu tiên).")
    stats = db.summary()
except Exception as exc:
    st.error("Không kết nối được MySQL. Kiểm tra MySQL Server và cấu hình MYSQL_* trong .env.")
    st.code(str(exc))
    st.stop()

# KPI: these count chat_log rows, NOT products/combo SKUs.
topics = pd.DataFrame(stats.get("topics") or [], columns=["topic", "n"])
if not topics.empty:
    topics["n"] = pd.to_numeric(topics["n"], errors="coerce").fillna(0).astype(int)
combo_questions = int(topics.loc[topics["topic"].eq("Combo"), "n"].sum()) if not topics.empty else 0

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Tổng câu hỏi", f"{stats['total']:,}")
k2.metric("Có phản hồi", f"{stats['total'] - stats['review']:,}")
k3.metric("Cần xem lại", f"{stats['review']:,}")
k4.metric("Hỏi về Combo", f"{combo_questions:,}")
k5.metric("Bản ghi kiến thức", f"{stats['docs']:,}")
st.caption("ℹ️ 'Hỏi về Combo' là **số lượt hỏi thuộc chủ đề Combo**, không phải tổng số combo đang bán. 'Có phản hồi' không chứng minh câu trả lời chính xác.")

def get_bot_label_counts():
    """Count knowledge *records* by the original JSONL label saved in MySQL payload.

    A sample is one knowledge_items record, not one alias/question inside a record.
    Do not read local JSONL for these KPIs because Dashboard edits are stored in MySQL.
    """
    connection = db.connect()
    try:
        with connection.cursor() as cursor:
            cursor.execute("SELECT payload, source_kind FROM knowledge_items")
            rows = cursor.fetchall()
    finally:
        connection.close()
    counts = Counter()
    examples = {}
    for row in rows:
        if row["source_kind"] != "knowledge":
            continue
        try:
            record = json.loads(row["payload"])
            label = str(record.get("label") or "Chưa gán nhãn").strip() or "Chưa gán nhãn"
            counts[label] += 1
            examples.setdefault(label, str(record.get("title") or record.get("id") or "")[:120])
        except (json.JSONDecodeError, TypeError, ValueError):
            counts["Payload không hợp lệ"] += 1
    result = pd.DataFrame(
        [{"Label": label, "Số sample": count, "Ví dụ sample": examples.get(label, "")}
         for label, count in counts.most_common()],
        columns=["Label", "Số sample", "Ví dụ sample"],
    )
    return result


tab1, tab_labels, tab2, tab3 = st.tabs([
    "📈 Nhu cầu khách hàng", "🏷️ Dữ liệu chatbot theo label",
    "🗂️ Quản lý dữ liệu (CRUD)", "⚙️ Đồng bộ",
])
with tab1:
    st.subheader("Số câu hỏi theo chủ đề")
    if not topics.empty:
        # Explicit quantitative axis starts at zero and extends beyond the largest value,
        # with labels so that a bar of value 2 cannot be misunderstood as cut off.
        import altair as alt
        sorted_topics = topics.sort_values("n", ascending=False)
        maximum = max(int(sorted_topics["n"].max()), 1)
        padded_max = max(3, int(maximum * 1.25) + 1)
        base = alt.Chart(sorted_topics).encode(
            y=alt.Y("topic:N", sort="-x", title=None,
                    axis=alt.Axis(labelFontSize=13, labelLimit=220)),
            x=alt.X("n:Q", title="Số lượt hỏi", scale=alt.Scale(domain=[0, padded_max], nice=True),
                    axis=alt.Axis(format="d", tickMinStep=1, labelFontSize=12)),
        )
        bars = base.mark_bar(color="#d8212d", cornerRadiusEnd=6, size=26)
        values = base.mark_text(align="left", dx=7, fontSize=13, fontWeight="bold", color="#602027").encode(text=alt.Text("n:Q", format="d"))
        chart = (bars + values).properties(height=max(270, len(sorted_topics) * 49), padding={"right": 30})
        st.altair_chart(chart, use_container_width=True)
    else:
        st.info("Chưa có câu hỏi được ghi vào MySQL. Hãy chạy chatbot và nhập thử câu hỏi.")

    st.subheader("Câu hỏi cần nhân viên xem lại")
    if stats["pending"]:
        st.dataframe(pd.DataFrame(stats["pending"]), use_container_width=True, hide_index=True)
    else:
        st.success("Chưa có câu hỏi được bộ lọc đánh dấu cần xem lại.")
    st.download_button("⬇️ Xuất báo cáo CSV", db.export_logs_csv(), file_name="bao_cao_chatbot.csv", mime="text/csv")

with tab_labels:
    st.subheader("Tổng hợp dữ liệu huấn luyện/tra cứu của chatbot theo label")
    st.caption("Nguồn: bảng knowledge_items trong MySQL, cột payload.label. "
               "1 sample = 1 bản ghi kiến thức; không phải lượt hỏi của khách hay số câu trong trường questions.")
    try:
        label_df = get_bot_label_counts()
    except Exception as exc:
        st.error(f"Không đọc được thống kê nhãn từ MySQL: {exc}")
        label_df = pd.DataFrame(columns=["Label", "Số sample", "Ví dụ sample"])

    total_samples = int(label_df["Số sample"].sum()) if not label_df.empty else 0
    num_labels = len(label_df)
    biggest_label = str(label_df.iloc[0]["Label"]) if not label_df.empty else "—"
    k_a, k_b, k_c = st.columns(3)
    k_a.metric("Tổng sample kiến thức", f"{total_samples:,}")
    k_b.metric("Số label", f"{num_labels:,}")
    k_c.metric("Label nhiều sample nhất", biggest_label)
    if label_df.empty:
        st.info("Chưa có bản ghi kiến thức trong MySQL để thống kê. "
                "Kiểm tra dữ liệu đã được import vào knowledge_items chưa.")
    else:
        label_df = label_df.copy()
        label_df["Tỷ lệ (%)"] = (100 * label_df["Số sample"] / total_samples).round(1)
        st.markdown("**Số sample theo từng label**")
        import altair as alt
        label_max = max(3, int(label_df["Số sample"].max() * 1.22) + 1)
        label_base = alt.Chart(label_df).encode(
            y=alt.Y("Label:N", sort="-x", title=None,
                    axis=alt.Axis(labelFontSize=13, labelLimit=200)),
            x=alt.X("Số sample:Q", title="Số bản ghi (sample)",
                    scale=alt.Scale(domain=[0, label_max], nice=True),
                    axis=alt.Axis(format="d", tickMinStep=1)),
        )
        bars = label_base.mark_bar(color="#c92532", cornerRadiusEnd=5, size=25)
        nums = label_base.mark_text(align="left", dx=7, fontSize=13,
                                    fontWeight="bold").encode(text=alt.Text("Số sample:Q", format="d"))
        st.altair_chart((bars + nums).properties(height=max(260, len(label_df)*47)),
                        use_container_width=True)
        st.markdown("**Bảng tổng hợp label và sample**")
        st.dataframe(label_df[["Label", "Số sample", "Tỷ lệ (%)", "Ví dụ sample"]],
                     hide_index=True, use_container_width=True)
        st.download_button("⬇️ Tải thống kê label (CSV)",
                           label_df.to_csv(index=False).encode("utf-8-sig"),
                           file_name="jollibee_label_samples.csv", mime="text/csv")
        st.info("Thống kê này phản ánh **dữ liệu trong MySQL**, không chứng minh chatbot "
                "đã cập nhật embedding index. Sau khi sửa dữ liệu vẫn cần làm mới "
                "chỉ mục nếu chatbot dùng embedding.")

with tab2:
    kind = st.radio("Dữ liệu", options=["knowledge", "promotion"],
                    format_func=lambda x: "Kiến thức Jollibee" if x == "knowledge" else "Khuyến mãi", horizontal=True)
    search = st.text_input("Tìm tên / nhóm dữ liệu", placeholder="Ví dụ: gà giòn")
    items = db.list_items(kind, search)
    st.dataframe(pd.DataFrame(items), use_container_width=True, hide_index=True)
    choices = {"➕ Thêm bản ghi mới": ""}
    choices.update({f"{x['title'][:65]} | {x['id']}": x["id"] for x in items})
    selected = st.selectbox("Chọn để thêm hoặc chỉnh sửa", list(choices.keys()))
    uid = choices[selected]
    original = db.get_item(uid) if uid else None
    with st.form("editor"):
        new_id = st.text_input("ID (không đổi ID bản ghi cũ)", value=uid or "custom-" + uuid.uuid4().hex[:12], disabled=bool(uid))
        title = st.text_input("Tên món / câu hỏi / chương trình", value=original["title"] if original else "")
        category = st.text_input("Nhóm", value=original["category"] if original else "FAQ")
        content = st.text_area("Nội dung", value=original["content"] if original else "", height=150)
        save = st.form_submit_button("💾 Lưu vào MySQL và cập nhật JSONL")
    if save:
        if not title.strip() or not content.strip():
            st.error("Phải nhập tên và nội dung.")
        else:
            try:
                db.upsert(new_id, kind, title.strip(), category.strip(), content.strip())
                st.success("Đã lưu MySQL và xuất JSONL. Nếu sử dụng embedding, cần cập nhật chỉ mục trước khi kiểm tra chatbot.")
                st.rerun()
            except Exception as exc:
                st.error(str(exc))
    if uid:
        with st.expander("🗑️ Xóa bản ghi này"):
            confirm = st.checkbox("Tôi xác nhận muốn xóa bản ghi đã chọn.")
            if st.button("Xóa bản ghi", disabled=not confirm):
                try:
                    db.delete_item(uid)
                    st.success("Đã xóa.")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))
with tab3:
    st.write("MySQL quản lý dữ liệu; JSONL được xuất từ MySQL để chatbot tra cứu. Cập nhật JSONL **không tự động** tạo lại embedding index.")
    if st.button("🔄 Xuất dữ liệu từ MySQL ra JSONL"):
        try:
            db.export_cache()
            st.success("Đã xuất dữ liệu MySQL ra JSONL. Cần làm mới chỉ mục tìm kiếm nếu dùng embedding.")
        except Exception as exc:
            st.error(str(exc))
    st.warning("Chỉ tự nhập JSONL nếu MySQL trống. Việc crawl thêm dữ liệu cần import bổ sung riêng.")
