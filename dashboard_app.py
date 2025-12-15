import pandas as pd
import streamlit as st

st.set_page_config(page_title="VectorFraud Dashboard", layout="wide")

CSV_PATH = "Data/decisions.csv"

st.title("VectorFraud — Decisions Dashboard")

# ---- Load ----
@st.cache_data
def load_decisions(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # basic cleanup
    if "created_at" in df.columns:
        df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
    if "score" in df.columns:
        df["score"] = pd.to_numeric(df["score"], errors="coerce")
    return df

try:
    df = load_decisions(CSV_PATH)
except FileNotFoundError:
    st.error(f"Could not find {CSV_PATH}. Make sure you have scored at least one txn.")
    st.stop()

if df.empty:
    st.warning("decisions.csv exists but is empty. Hit /score once, then refresh.")
    st.stop()

# ---- Sidebar filters ----
st.sidebar.header("Filters")
decisions = sorted(df["decision"].dropna().unique().tolist()) if "decision" in df.columns else []
decision_filter = st.sidebar.multiselect("Decision", decisions, default=decisions)

min_score, max_score = float(df["score"].min()), float(df["score"].max())
score_cut = st.sidebar.slider("Minimum score", 0.0, 1.0, float(min_score))

df_f = df.copy()
if decision_filter:
    df_f = df_f[df_f["decision"].isin(decision_filter)]
df_f = df_f[df_f["score"] >= score_cut]

# ---- KPIs ----
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Rows", f"{len(df_f):,}")
c2.metric("Avg score", f"{df_f['score'].mean():.4f}")
c3.metric("ALLOW", f"{(df_f['decision'] == 'ALLOW').sum():,}" if "decision" in df_f.columns else "—")
c4.metric("REVIEW", f"{(df_f['decision'] == 'REVIEW').sum():,}" if "decision" in df_f.columns else "—")
c5.metric("BLOCK", f"{(df_f['decision'] == 'BLOCK').sum():,}" if "decision" in df_f.columns else "—")

st.divider()

# ---- Charts ----
left, right = st.columns(2)

with left:
    st.subheader("Score distribution")
    st.bar_chart(df_f["score"].dropna(), height=250)

with right:
    st.subheader("Score over time")
    if "created_at" in df_f.columns and df_f["created_at"].notna().any():
        tmp = df_f.dropna(subset=["created_at"]).sort_values("created_at")
        tmp = tmp.set_index("created_at")
        st.line_chart(tmp["score"], height=250)
    else:
        st.info("No created_at timestamps found (or all null).")

st.divider()

# ---- Top risky entities ----
l2, r2 = st.columns(2)

with l2:
    st.subheader("Top risky users (by max score)")
    if "user_id" in df_f.columns:
        top_users = (
            df_f.groupby("user_id")["score"]
            .max()
            .sort_values(ascending=False)
            .head(10)
            .reset_index()
        )
        st.dataframe(top_users, use_container_width=True)
    else:
        st.info("user_id not in CSV.")

with r2:
    st.subheader("Top risky merchants (by max score)")
    if "merchant" in df_f.columns:
        top_merch = (
            df_f.groupby("merchant")["score"]
            .max()
            .sort_values(ascending=False)
            .head(10)
            .reset_index()
        )
        st.dataframe(top_merch, use_container_width=True)
    else:
        st.info("merchant not in CSV.")

st.divider()

# ---- Raw table ----
st.subheader("Recent decisions")
show_cols = [c for c in ["created_at", "txn_id", "user_id", "merchant", "score", "decision", "model_version"] if c in df_f.columns]
st.dataframe(df_f.sort_values(show_cols[0], ascending=False).head(200) if show_cols and show_cols[0] == "created_at" else df_f.head(200),
             use_container_width=True)