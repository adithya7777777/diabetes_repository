
import streamlit as st
import pandas as pd

from Database.db_connection import get_diabetes_data

st.set_page_config(
    page_title="Dataset Overview",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Diabetes Dataset Overview")

st.write(
    "Explore patient records and statistical information "
    "from the diabetes dataset stored in MySQL."
)

@st.cache_data
def load_data():
    return get_diabetes_data()

try:
    df = load_data()

    # Remove database ID from dataset analysis
    data = df.drop(columns=["Patient_ID"])

    st.subheader("Dataset Summary")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Records", len(data))

    with col2:
        st.metric("Total Features", len(data.columns) - 1)

    with col3:
        st.metric(
            "Diabetes Cases",
            int((data["Outcome"] == 1).sum())
        )

    with col4:
        st.metric(
            "Non-Diabetes Cases",
            int((data["Outcome"] == 0).sum())
        )

    st.divider()

    # Dataset preview
    st.subheader("Complete Dataset")

    search = st.text_input("Search records")

    if search:
        filtered_data = data[
            data.astype(str).apply(
                lambda column: column.str.contains(
                    search, case=False, na=False
                )
            ).any(axis=1)
        ]
    else:
        filtered_data = data

    st.dataframe(
        filtered_data,
        use_container_width=True,
        height=350
    )

    st.caption(f"Displaying {len(filtered_data)} matching records.")

    st.divider()

    # Filter by outcome
    st.subheader("Filter by Diabetes Outcome")

    outcome = st.selectbox(
        "Select Outcome",
        ["All", "Diabetes (1)", "Non-Diabetes (0)"]
    )

    if outcome == "Diabetes (1)":
        outcome_data = data[data["Outcome"] == 1]
    elif outcome == "Non-Diabetes (0)":
        outcome_data = data[data["Outcome"] == 0]
    else:
        outcome_data = data

    st.dataframe(outcome_data, use_container_width=True)

    st.divider()

    # Select columns
    st.subheader("Select Dataset Features")

    selected_columns = st.multiselect(
        "Choose columns to display",
        options=list(data.columns),
        default=list(data.columns)
    )

    if selected_columns:
        st.dataframe(
            data[selected_columns],
            use_container_width=True
        )
    else:
        st.warning("Please select at least one column.")

    st.divider()

    # Statistical summary
    st.subheader("Statistical Summary")

    st.dataframe(
        data.describe().round(2),
        use_container_width=True
    )

    st.divider()

    # Missing values
    st.subheader("Missing Value Analysis")

    missing_data = pd.DataFrame({
        "Column": data.columns,
        "Missing Values": data.isnull().sum().values,
        "Data Type": data.dtypes.astype(str).values
    })

    st.dataframe(missing_data, use_container_width=True)

except Exception as e:
    st.error(f"Unable to load dataset: {e}")
