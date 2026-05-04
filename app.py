import streamlit as st
import pandas as pd
from backend import (
    load_file,
    raw_preview_dataframe,
    run_optimizer,
    make_display_safe
)

st.set_page_config(page_title="Auto Data Detection Model", layout="wide")

st.title("🧠 Auto Data Detection Model")
st.caption("Upload one mixed dataset, paste your task prompt, and retrieve the best matching recommendations.")

# =========================================================
# SIDEBAR
# =========================================================
with st.sidebar:
    st.header("Settings")
    top_flights = st.slider("Top Flights", 1, 10, 3)
    top_hotels = st.slider("Top Hotels", 1, 10, 3)
    top_pois = st.slider("Top POIs", 1, 10, 5)
    show_debug = st.checkbox("Show Debug Sections", value=False)

# =========================================================
# INPUTS
# =========================================================
st.subheader("1) Upload Dataset")
uploaded_file = st.file_uploader("Upload TXT, CSV, or Excel file", type=["txt", "csv", "xlsx"])

st.subheader("2) Paste Task Prompt")
prompt = st.text_area(
    "Paste your prompt here",
    height=220,
    placeholder="Example: Find the cheapest well-rated travel plan with low layovers, good baggage, 3-star hotels, and historical POIs..."
)

raw_text = None

if uploaded_file:
    try:
        raw_text = load_file(uploaded_file)
        st.success("Dataset loaded successfully.")

        with st.expander("Preview Uploaded Raw Data"):
            preview_df = raw_preview_dataframe(raw_text, n=25)
            st.dataframe(make_display_safe(preview_df), use_container_width=True)
            st.write(f"Preview Rows: {preview_df.shape[0]} | Preview Columns: {preview_df.shape[1]}")

    except Exception as e:
        st.error(f"File loading error: {e}")

# =========================================================
# RUN
# =========================================================
if st.button("🚀 Generate Best Match", use_container_width=True):
    if raw_text is None:
        st.warning("Please upload a dataset.")
    elif not prompt.strip():
        st.warning("Please paste the task prompt.")
    else:
        try:
            result = run_optimizer(raw_text, prompt)

            constraints = result["constraints"]
            best_flights = result["best_flights"].head(top_flights)
            best_hotels = result["best_hotels"].head(top_hotels)
            best_pois = result["best_pois"].head(top_pois)
            cost_summary = result["cost_summary"]
            section_counts = result["section_counts"]
            sections = result["sections"]
            summary_text = result["summary_text"]

            st.success("Best match generated successfully.")

            # -------------------------------------------------
            # TOP SUMMARY
            # -------------------------------------------------
            st.subheader("📌 Recommendation Summary")
            st.code(summary_text, language="text")

            c1, c2 = st.columns(2)

            with c1:
                st.subheader("🧾 Parsed Prompt")
                st.json(constraints)

            with c2:
                st.subheader("💰 Cost Summary")
                st.json(cost_summary)

            # -------------------------------------------------
            # SECTION COUNTS
            # -------------------------------------------------
            st.subheader("📊 Auto-Detected Sections")
            section_df = pd.DataFrame(
                [{"Section": k, "Rows Detected": v} for k, v in section_counts.items()]
            )
            st.dataframe(make_display_safe(section_df), use_container_width=True)

            # -------------------------------------------------
            # FLIGHTS
            # -------------------------------------------------
            st.subheader("✈ Best Flights")
            if not best_flights.empty:
                st.dataframe(make_display_safe(best_flights), use_container_width=True)
            else:
                st.warning("No flight rows detected from uploaded file.")

            # -------------------------------------------------
            # HOTELS
            # -------------------------------------------------
            st.subheader("🏨 Best Hotels")
            if not best_hotels.empty:
                st.dataframe(make_display_safe(best_hotels), use_container_width=True)
            else:
                st.warning("No hotel rows detected from uploaded file.")

            # -------------------------------------------------
            # POIs
            # -------------------------------------------------
            st.subheader("📍 Best POIs")
            if not best_pois.empty:
                st.dataframe(make_display_safe(best_pois), use_container_width=True)
            else:
                st.warning("No POI rows detected from uploaded file.")

            # -------------------------------------------------
            # DEBUG
            # -------------------------------------------------
            if show_debug:
                with st.expander("🔍 Debug: Parsed Sections", expanded=False):
                    for section_name, section_df in sections.items():
                        st.markdown(f"### {section_name}")
                        if not section_df.empty:
                            st.dataframe(make_display_safe(section_df.head(10)), use_container_width=True)
                        else:
                            st.write("No rows found.")

        except Exception as e:
            st.error(f"Processing error: {e}")