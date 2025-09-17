import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import openai
import os
from dotenv import load_dotenv
from itertools import combinations

# --- Initialization ---
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY") or st.secrets.get("OPENAI_API_KEY")
if OPENAI_API_KEY:
    openai.api_key = OPENAI_API_KEY

st.set_page_config(page_title="Advanced AI Data Analyzer", layout="wide")

# --- Helper functions ---
@st.cache_data
def read_file(uploaded_file):
    if uploaded_file.name.lower().endswith('.csv'):
        return pd.read_csv(uploaded_file)
    else:
        return pd.read_excel(uploaded_file)

@st.cache_data
def summarize_df(df):
    desc = df.describe(include='all').transpose()
    missing = df.isna().sum()
    types = df.dtypes
    summary = desc.to_string()
    summary += "\n\nColumn types and missing values:\n"
    for col in df.columns:
        summary += f"{col} — type: {types[col]} — missing: {missing[col]}\n"
    return summary

def call_openai_insights(prompt, model_preference=["gpt-4o-mini","gpt-3.5-turbo"]):
    if not openai.api_key:
        return "OpenAI API key not found. Set OPENAI_API_KEY in .env or Streamlit secrets."
    for model in model_preference:
        try:
            resp = openai.ChatCompletion.create(
                model=model,
                messages=[
                    {"role":"system","content":"You are a concise data analyst."},
                    {"role":"user","content":prompt}
                ],
                temperature=0.3,
                max_tokens=1000
            )
            choice = resp.choices[0]
            if hasattr(choice,'message'):
                return choice.message.get('content')
            elif 'message' in choice:
                return choice['message'].get('content')
            elif 'text' in choice:
                return choice['text']
        except Exception as e:
            last_err = e
            continue
    return f"OpenAI request failed: {str(last_err)}"

def build_prompt(df):
    desc = df.describe(include='all').to_string()
    preview = df.head(10).to_csv(index=False)
    cols = ', '.join(df.columns.tolist())
    prompt = (
        "You are an expert data analyst. Provide:\n"
        "1) Executive summary (3-6 bullets)\n"
        "2) Top 3 KPIs to track and why\n"
        "3) Anomalies / data quality issues\n"
        "4) Recommendations for next analyses or visualizations\n\n"
        f"Columns: {cols}\nSummary:\n{desc}\nPreview:\n{preview}\nBe concise and use bullets."
    )
    return prompt

def generate_plot(df, x, y, chart_type, color=None):
    if chart_type == 'Scatter':
        fig = px.scatter(df, x=x, y=y, color=color, title=f"{y} vs {x}")
    elif chart_type == 'Line':
        fig = px.line(df, x=x, y=y, color=color, title=f"{y} over {x}")
    elif chart_type == 'Bar':
        fig = px.bar(df, x=x, y=y, color=color, title=f"{y} by {x}")
    elif chart_type == 'Pie':
        fig = px.pie(df, names=x, values=y, title=f"{y} distribution by {x}")
    elif chart_type == 'Stacked Bar':
        fig = px.bar(df, x=x, y=y, color=color, barmode='stack', title=f"{y} stacked by {color}")
    else:
        fig = px.scatter(df, x=x, y=y)
    return fig

# --- Streamlit UI ---
st.title("📊 Advanced AI Data Analyzer")
st.write("Upload CSV/Excel, filter data, select two columns for comparison, visualize, and generate AI insights.")

# --- File Upload ---
uploaded_file = st.file_uploader("Upload CSV/Excel", type=["csv","xlsx"])
if uploaded_file:
    df = read_file(uploaded_file)
    
    st.subheader("Data Preview")
    st.dataframe(df.head(200))
    
    st.subheader("Summary")
    st.text(summarize_df(df))
    
    # --- Filters ---
    st.sidebar.header("Filter Data")
    filter_cols = st.sidebar.multiselect("Select columns to filter", df.columns.tolist())
    filtered_df = df.copy()
    for col in filter_cols:
        unique_vals = df[col].unique().tolist()
        selected_vals = st.sidebar.multiselect(f"Filter {col}", unique_vals, default=unique_vals)
        filtered_df = filtered_df[filtered_df[col].isin(selected_vals)]
    
    # --- Comparison Selection ---
    st.sidebar.header("Select Two Columns for Comparison")
    numeric_cols = filtered_df.select_dtypes(include=['number','object']).columns.tolist()
    if len(numeric_cols) >= 2:
        selected_cols = st.sidebar.multiselect("Pick exactly 2 columns", numeric_cols, default=numeric_cols[:2])
        if len(selected_cols) != 2:
            st.warning("Please select exactly 2 columns for comparison.")
        else:
            x_col, y_col = selected_cols
            # --- Chart Type ---
            chart_type = st.sidebar.selectbox("Chart Type", ['Scatter','Line','Bar','Pie','Stacked Bar'])
            color_col = st.sidebar.selectbox("Optional Color/Category", [None]+filtered_df.columns.tolist())
            fig = generate_plot(filtered_df, x_col, y_col, chart_type, color=color_col)
            st.subheader(f"Visualization: {chart_type}")
            st.plotly_chart(fig, use_container_width=True)
            
            # --- Venn Diagram (if both are categorical) ---
            if filtered_df[x_col].dtype == 'object' and filtered_df[y_col].dtype == 'object':
                st.subheader("Venn Diagram (categorical overlap)")
                set1 = set(filtered_df[x_col].dropna())
                set2 = set(filtered_df[y_col].dropna())
                fig_venn = ff.create_venn([set1,set2], ["X: "+x_col,"Y: "+y_col])
                st.plotly_chart(fig_venn)
    
    # --- AI Insights ---
    st.subheader("AI Insights")
    if OPENAI_API_KEY:
        if st.button("Generate AI Insights"):
            with st.spinner("Generating AI insights..."):
                prompt = build_prompt(filtered_df)
                ai_text = call_openai_insights(prompt)
                st.markdown(ai_text)
                st.session_state['ai_text'] = ai_text
    else:
        st.info("Set OPENAI_API_KEY to generate insights.")
    
    # --- Download filtered CSV ---
    st.download_button("Download filtered CSV", filtered_df.to_csv(index=False).encode('utf-8'), "filtered_data.csv","text/csv")

else:
    st.info("Upload a CSV or Excel file to start analysis.")
