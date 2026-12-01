"""Halaman Menu 5: Komentar Publik (Guestbook / Feedback)."""

from __future__ import annotations

from pymongo import MongoClient
from pymongo.errors import PyMongoError
import streamlit as st

from src.database import fetch_public_comments, insert_public_comment
from src.views.components import format_wib_timestamp, render_mongo_warning


def render_guestbook_page(mongo_client: MongoClient | None) -> None:
    """Merender form komentar publik dan daftar komentar real-time dari MongoDB."""
    st.header("Menu 5: Komentar Publik (Guestbook / Feedback)")
    st.write(
        "Berikan masukan, kesan, atau evaluasi terhadap aplikasi Machine Learning ini. "
        "Komentar tersimpan secara persisten di collection `public_comments` pada MongoDB Atlas."
    )

    if mongo_client is None:
        render_mongo_warning()
        return

    st.subheader("Tulis Komentar Baru")
    with st.form("public_comment_form", clear_on_submit=True):
        col1, col2 = st.columns(2)
        with col1:
            visitor_name = st.text_input(
                "Nama Pengunjung *",
                placeholder="Masukkan nama Anda",
            )
        with col2:
            affiliation = st.text_input(
                "Asal / Instansi (Opsional)",
                placeholder="Misal: FTI UKSW / Mahasiswa",
            )

        rating = st.select_slider(
            "Rating Aplikasi",
            options=[1, 2, 3, 4, 5],
            value=5,
            format_func=lambda val: f"{'⭐' * val} ({val}/5)",
        )
        comment_text = st.text_area(
            "Isi Komentar *",
            placeholder="Tuliskan komentar atau saran Anda di sini...",
            height=110,
        )

        submitted = st.form_submit_button("Kirim Komentar", type="primary")
        if submitted:
            if not visitor_name.strip() or not comment_text.strip():
                st.error("Nama Pengunjung dan Isi Komentar wajib diisi dan tidak boleh kosong.")
            else:
                try:
                    insert_public_comment(
                        client=mongo_client,
                        name=visitor_name,
                        comment=comment_text,
                        rating=int(rating),
                        affiliation=affiliation,
                    )
                    st.success("Terima kasih! Komentar Anda telah berhasil disimpan ke MongoDB.")
                except ValueError as exc:
                    st.error(str(exc))
                except PyMongoError as exc:
                    st.error(f"Gagal menyimpan komentar ke MongoDB: {exc}")

    st.subheader("Daftar Komentar Pengunjung")
    try:
        comments = fetch_public_comments(mongo_client)
    except PyMongoError as exc:
        st.error(f"Gagal memuat komentar dari MongoDB: {exc}")
        return

    if not comments:
        st.info("Belum ada komentar publik yang masuk. Jadilah pengunjung pertama yang memberi ulasan!")
        return

    avg_rating = sum(c["rating"] for c in comments) / len(comments)
    s1, s2 = st.columns(2)
    s1.metric("Total Komentar", f"{len(comments)} ulasan")
    s2.metric("Rata-Rata Rating", f"{avg_rating:.2f} / 5.00 ⭐")

    for item in comments:
        stars = "⭐" * item["rating"]
        timestamp_str = format_wib_timestamp(item["created_at"])
        with st.container(border=True):
            top_left, top_right = st.columns([3, 1.4])
            with top_left:
                affiliation_badge = (
                    f" — *{item['affiliation']}*"
                    if item["affiliation"] and item["affiliation"] != "-"
                    else ""
                )
                st.markdown(f"**{item['name']}**{affiliation_badge}")
            with top_right:
                st.markdown(
                    f"<div style='text-align:right'>{stars}</div>",
                    unsafe_allow_html=True,
                )
            st.write(item["comment"])
            st.caption(f"Dikirim pada: {timestamp_str}")
