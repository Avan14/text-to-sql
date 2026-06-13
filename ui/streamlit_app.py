"""
ui/streamlit_app.py

Streamlit frontend for the Text-to-SQL system.
Communicates with the FastAPI backend.
"""
import os
import requests
import streamlit as st
import pandas as pd

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

st.set_page_config(
    page_title="Text-to-SQL Assistant",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 Ask your database anything")
st.markdown("Enter a natural language question, and I'll translate it to SQL and fetch the results.")

# --- Sidebar ---
with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Schema context tables (top_k)", min_value=1, max_value=20, value=5)
    max_retries = st.slider("Max correction attempts", min_value=1, max_value=5, value=3)
    
    st.markdown("---")
    if st.button("Check API Health"):
        try:
            resp = requests.get(f"{API_BASE_URL}/health", timeout=5)
            if resp.status_code == 200:
                st.success("API is healthy!")
                st.json(resp.json())
            else:
                st.error(f"API returned status {resp.status_code}")
        except Exception as e:
            st.error(f"Failed to connect to API: {e}")

# --- Main UI ---
question = st.text_input("Question:", placeholder="e.g., Show me the top 5 customers by revenue")

if st.button("Submit", type="primary") or question:
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Generating and executing SQL..."):
            try:
                payload = {
                    "question": question,
                    "top_k": top_k,
                    "max_retries": max_retries
                }
                
                resp = requests.post(f"{API_BASE_URL}/query", json=payload)
                
                if resp.status_code == 200:
                    data = resp.json()
                    
                    # Metadata badges
                    col1, col2, col3, col4 = st.columns(4)
                    col1.metric("Rows Returned", data["row_count"])
                    col2.metric("Latency", f"{data['total_latency_ms']:.0f} ms")
                    
                    attempt_color = "normal"
                    if data["attempts"] > 1:
                        attempt_color = "inverse"
                    col3.metric("Attempts", data["attempts"], delta_color=attempt_color)
                    
                    if data.get("from_cache"):
                        col4.success("⚡ Cache Hit")
                    
                    # SQL Expander
                    with st.expander("Show Generated SQL", expanded=False):
                        st.code(data["sql"], language="sql")
                        
                        if data.get("attempt_details") and len(data["attempt_details"]) > 1:
                            st.markdown("### Correction History")
                            for attempt in data["attempt_details"]:
                                status = "✅ Success" if attempt["success"] else f"❌ Failed ({attempt['error_type']})"
                                st.markdown(f"**Attempt {attempt['attempt']}**: {status}")
                                if not attempt["success"]:
                                    st.error(attempt["error_message"])
                                st.code(attempt["sql"], language="sql")
                                
                    # Results Table
                    st.markdown("### Results")
                    if data["row_count"] > 0:
                        df = pd.DataFrame(data["rows"], columns=data["columns"])
                        st.dataframe(df, use_container_width=True)
                        
                        # Download CSV
                        csv = df.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            label="⬇ Download CSV",
                            data=csv,
                            file_name="results.csv",
                            mime="text/csv",
                        )
                    else:
                        st.info("Query returned 0 rows.")
                        
                elif resp.status_code == 422:
                    error_data = resp.json().get("detail", {})
                    if isinstance(error_data, dict):
                        st.error(f"**Failed to generate SQL**: {error_data.get('error', 'Unknown error')}")
                        st.markdown(f"**Error Details**: {error_data.get('detail', '')}")
                        st.markdown(f"**Attempts Made**: {error_data.get('attempts', 0)}")
                        st.markdown("**Last Attempted SQL**:")
                        st.code(error_data.get('last_sql', ''), language="sql")
                    else:
                         st.error(f"API Error 422: {error_data}")
                else:
                    st.error(f"API Error {resp.status_code}: {resp.text}")
                    
            except Exception as e:
                st.error(f"Connection error: {e}")
