"""Entry point aplikasi Streamlit: Dashboard Machine Learning - Tes Akhir Semester."""

from __future__ import annotations

from pymongo import MongoClient
import streamlit as st

from src.config import APP_TITLE, MENU_OPTIONS, MONGO_DB_NAME, STUDENT_INFO
from src.database import create_mongo_client
from src.views.classification import render_classification_page
from src.views.clustering import render_clustering_page
from src.views.components import render_app_header
from src.views.guestbook import render_guestbook_page
from src.views.regression import render_regression_page
from src.views.retraining import render_retraining_page

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _get_secret_mongo_uri() -> str:
    """Membaca MONGO_URI dari st.secrets secara aman jika tersedia."""
    try:
        return str(st.secrets["MONGO_URI"]).strip()
    except Exception:
        return ""


@st.cache_resource(show_spinner=False)
def _connect_cached_mongo(uri: str) -> MongoClient:
    """Membuat dan memverifikasi MongoClient yang di-cache per URI."""
    client = create_mongo_client(uri, timeout_ms=5000)
    client.admin.command("ping")
    return client


def _render_sidebar() -> tuple[str, MongoClient | None]:
    """Merender sidebar identitas, navigasi menu, dan pengaturan koneksi MongoDB."""
    with st.sidebar:
        st.markdown("### Identitas Pembuat")
        st.info(
            f"**Nama:** {STUDENT_INFO['nama']}\n\n"
            f"**NIM:** {STUDENT_INFO['nim']}\n\n"
            f"**Mata Kuliah:** {STUDENT_INFO['mata_kuliah']}\n\n"
            f"**Dosen:** {STUDENT_INFO['dosen']}"
        )

        st.markdown("### Navigasi Menu")
        selected_menu = st.radio(
            "Pilih Halaman:",
            options=MENU_OPTIONS,
            index=0,
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown("### Pengaturan MongoDB")

        secret_uri = _get_secret_mongo_uri()
        if secret_uri:
            active_uri = secret_uri
            st.caption("Sumber URI: `st.secrets[\"MONGO_URI\"]`")
        else:
            st.caption("`MONGO_URI` belum diset di secrets. Gunakan input manual untuk testing lokal:")
            active_uri = st.text_input(
                "MongoDB URI (Manual Fallback)",
                value=st.session_state.get("manual_mongo_uri", ""),
                type="password",
                placeholder="mongodb+srv://user:pass@cluster.mongodb.net/",
                key="manual_mongo_uri_input",
            ).strip()
            st.session_state["manual_mongo_uri"] = active_uri

        mongo_client: MongoClient | None = None
        if active_uri:
            try:
                mongo_client = _connect_cached_mongo(active_uri)
                st.success(f"Terhubung (`{MONGO_DB_NAME}`)")
            except Exception as exc:
                st.error(f"Koneksi gagal: {exc}")
        else:
            st.warning("Belum terhubung (hanya menu 1–3 aktif penuh).")

    return selected_menu, mongo_client


def main() -> None:
    """Menjalankan alur utama Dashboard Machine Learning."""
    selected_menu, mongo_client = _render_sidebar()
    render_app_header()

    if selected_menu == MENU_OPTIONS[0]:
        render_regression_page()
    elif selected_menu == MENU_OPTIONS[1]:
        render_classification_page()
    elif selected_menu == MENU_OPTIONS[2]:
        render_clustering_page()
    elif selected_menu == MENU_OPTIONS[3]:
        render_retraining_page(mongo_client)
    elif selected_menu == MENU_OPTIONS[4]:
        render_guestbook_page(mongo_client)


if __name__ == "__main__":
    main()
