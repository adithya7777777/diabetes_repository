
import streamlit as st
from pathlib import Path

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Diabetes Risk Prediction System",
    page_icon="🩺",
    layout="wide"
)

# --------------------------------------------------
# PROJECT PATH
# --------------------------------------------------

BASE_DIR = Path(__file__).parent
PAGES_DIR = BASE_DIR / "pages"


# --------------------------------------------------
# FIND PAGE FILES AUTOMATICALLY
# --------------------------------------------------

def find_page(prefix):

    matching_files = sorted(
        PAGES_DIR.glob(f"{prefix}_*.py")
    )

    if not matching_files:
        raise FileNotFoundError(
            f"No page file found starting with {prefix}_ "
            f"inside {PAGES_DIR}"
        )

    return str(matching_files[0])


# --------------------------------------------------
# PAGE NAVIGATION
# --------------------------------------------------

pages = [

    st.Page(
        str(BASE_DIR / "overview.py"),
        title="Data Overview",
        icon="🏠",
        default=True
    ),

    st.Page(
        find_page("1"),
        title="Data Analysis",
        icon="📊"
    ),

    st.Page(
        find_page("2"),
        title="Model Comparison",
        icon="🤖"
    ),

    st.Page(
        find_page("3"),
        title="Diabetes Prediction",
        icon="🩺"
    ),

    st.Page(
        find_page("4"),
        title="ANN Prediction",
        icon="🧠"
    ),

    st.Page(
        find_page("5"),
        title="Dataset Overview",
        icon="📁"
    ),

    st.Page(
        find_page("6"),
        title="About Project",
        icon="ℹ️"
    ),

    st.Page(
        find_page("7"),
        title="Diabetes Chatbot",
        icon="💬"
    )
]


# --------------------------------------------------
# RUN APPLICATION
# --------------------------------------------------

navigation = st.navigation(pages)

navigation.run()
