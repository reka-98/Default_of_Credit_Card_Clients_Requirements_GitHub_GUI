"""
Default of Credit Card Clients Analysis - Interactive GUI
-----------------------------------------------------------
Streamlit application (v2.0) built to accompany
`Default_of_Credit_Card_Clients_Analysis.ipynb`.

IMPORTANT: The dataset-loading logic below is intentionally identical to the
notebook's loading cell so that both deliverables read the same file, apply
the same column standardization, and therefore always produce the same
numbers. Keep the dataset in the same `dataset/` folder used by the notebook.

Run with:
    streamlit run app.py
"""

import io
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import streamlit as st

sns.set_theme(style="whitegrid")

st.set_page_config(
    page_title="Credit Card Default — Statistical Analysis GUI",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Part 2 (shared with the notebook) - Load the Dataset
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=True)
def load_dataset(uploaded_bytes: bytes | None = None, uploaded_name: str | None = None):
    """Load the dataset using the exact same search order and column
    standardization as the Jupyter notebook, so both deliverables agree."""

    possible_files = [
        Path("dataset/default of credit card clients.csv"),
        Path("dataset/kewan_ex.csv"),
        Path("default of credit card clients.csv"),
        Path("kewan_ex.csv"),
        Path("dataset/default of credit card clients.xls"),
        Path("default of credit card clients.xls"),
        Path("dataset/default of credit card clients.xlsx"),
    ]

    df = None
    source_note = ""

    if uploaded_bytes is not None:
        if uploaded_name.lower().endswith((".xls", ".xlsx")):
            try:
                df = pd.read_excel(io.BytesIO(uploaded_bytes), header=1)
            except Exception:
                df = pd.read_excel(io.BytesIO(uploaded_bytes))
        else:
            df = pd.read_csv(io.BytesIO(uploaded_bytes))
        source_note = f"Uploaded file: {uploaded_name}"
    else:
        file_path = next((p for p in possible_files if p.exists()), None)
        if file_path is not None:
            if file_path.suffix.lower() in [".xls", ".xlsx"]:
                try:
                    df = pd.read_excel(file_path, header=1)
                except Exception:
                    df = pd.read_excel(file_path)
            else:
                df = pd.read_csv(file_path)
            source_note = f"Loaded from: {file_path}"

    if df is None:
        return None, "No dataset found."

    df.columns = [str(c).strip() for c in df.columns]

    # Standardize the target variable name (same candidates as the notebook).
    target_candidates = [
        "default payment next month",
        "default_payment_next_month",
        "default payment",
        "default",
    ]
    lower_columns = {str(c).strip().lower(): c for c in df.columns}
    for candidate in target_candidates:
        if candidate in lower_columns:
            old_name = lower_columns[candidate]
            if old_name != "default":
                df = df.rename(columns={old_name: "default"})
            break

    if "ID" in df.columns:
        df = df.set_index("ID")

    return df, source_note


# ---------------------------------------------------------------------------
# Sidebar - dataset source
# ---------------------------------------------------------------------------

st.sidebar.title("⚙️ Dataset")
upload = st.sidebar.file_uploader(
    "Upload CSV/XLS (optional — otherwise the app looks in dataset/)",
    type=["csv", "xls", "xlsx"],
)

if upload is not None:
    df, source_note = load_dataset(upload.getvalue(), upload.name)
else:
    df, source_note = load_dataset()

st.sidebar.caption(source_note)

st.title("💳 Default of Credit Card Clients — Interactive Analysis")
st.caption(
    "Companion GUI for the statistical analysis notebook. "
    "Uses the same data-loading logic as `Default_of_Credit_Card_Clients_Analysis.ipynb`."
)

if df is None:
    st.error(
        "No dataset found. Place the dataset CSV/XLS inside a `dataset/` folder "
        "next to this file (same location the notebook expects), or upload it "
        "from the sidebar."
    )
    st.stop()

numeric_columns = df.select_dtypes(include=np.number).columns.tolist()
alpha_default = 0.05

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📁 Data Explorer",
        "📊 Descriptive & Visuals",
        "🎲 Probability Calculator",
        "🧪 Hypothesis Testing Lab",
    ]
)

# ---------------------------------------------------------------------------
# Tab 1 — Data Explorer
# ---------------------------------------------------------------------------
with tab1:
    st.subheader("Dataset Preview")
    c1, c2, c3 = st.columns(3)
    c1.metric("Observations", f"{df.shape[0]:,}")
    c2.metric("Variables", f"{df.shape[1]:,}")
    c3.metric("Duplicate rows", f"{df.duplicated().sum():,}")

    st.dataframe(df.head(20), use_container_width=True)

    st.subheader("Summary Table")
    st.dataframe(df.describe().T, use_container_width=True)

    st.subheader("Missing Values")
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if missing.empty:
        st.success("No missing values detected.")
    else:
        st.dataframe(missing.to_frame("Missing values"), use_container_width=True)

    st.subheader("Variable Selector & Outlier Filter")
    var = st.selectbox("Choose a numeric variable to inspect", numeric_columns)
    colA, colB = st.columns(2)
    vmin, vmax = float(df[var].min()), float(df[var].max())
    rng = colA.slider(
        f"Keep rows where {var} is between:",
        min_value=vmin,
        max_value=vmax,
        value=(vmin, vmax),
    )
    filtered = df[(df[var] >= rng[0]) & (df[var] <= rng[1])]
    colB.metric("Rows after filter", f"{len(filtered):,} / {len(df):,}")
    st.dataframe(filtered[[var]].describe().T, use_container_width=True)

# ---------------------------------------------------------------------------
# Tab 2 — Descriptive & Visuals
# ---------------------------------------------------------------------------
with tab2:
    st.subheader("Dynamic Visualizations")
    chart_type = st.radio(
        "Chart type",
        ["Histogram", "Box Plot", "Bar Chart", "Scatter Plot", "Correlation Heatmap"],
        horizontal=True,
    )

    if chart_type == "Histogram":
        var = st.selectbox("Variable", numeric_columns, key="hist_var")
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.histplot(df[var].dropna(), kde=True, ax=ax)
        ax.set_title(f"Histogram of {var}")
        st.pyplot(fig)

    elif chart_type == "Box Plot":
        var = st.selectbox("Variable", numeric_columns, key="box_var")
        group_by_default = "default" in df.columns
        split = st.checkbox("Split by default status", value=group_by_default)
        fig, ax = plt.subplots(figsize=(8, 4))
        if split and "default" in df.columns:
            sns.boxplot(data=df, x="default", y=var, ax=ax)
        else:
            sns.boxplot(y=df[var].dropna(), ax=ax)
        ax.set_title(f"Box Plot of {var}")
        st.pyplot(fig)

    elif chart_type == "Bar Chart":
        var = st.selectbox(
            "Variable", df.select_dtypes(include=["number", "object"]).columns.tolist(), key="bar_var"
        )
        counts = df[var].value_counts().head(20).sort_index()
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(counts.index.astype(str), counts.values)
        ax.set_title(f"Frequency of {var} (top 20 values)")
        plt.xticks(rotation=45)
        st.pyplot(fig)

    elif chart_type == "Scatter Plot":
        colx, coly = st.columns(2)
        x_var = colx.selectbox("X variable", numeric_columns, key="scatter_x")
        y_var = coly.selectbox(
            "Y variable", numeric_columns, index=min(1, len(numeric_columns) - 1), key="scatter_y"
        )
        hue = "default" if "default" in df.columns else None
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.scatterplot(data=df, x=x_var, y=y_var, hue=hue, alpha=0.5, ax=ax)
        ax.set_title(f"{y_var} vs {x_var}")
        st.pyplot(fig)

    else:  # Correlation Heatmap
        fig, ax = plt.subplots(figsize=(10, 8))
        corr = df[numeric_columns].corr()
        sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax)
        ax.set_title("Correlation Heatmap")
        st.pyplot(fig)

    if "default" in df.columns:
        st.subheader("Default vs. Non-default — Group Comparison")
        compare_cols = [c for c in ["LIMIT_BAL", "AGE", "BILL_AMT1", "PAY_AMT1"] if c in df.columns]
        if compare_cols:
            grouped = df.groupby("default")[compare_cols].agg(["mean", "median", "std"])
            st.dataframe(grouped, use_container_width=True)

# ---------------------------------------------------------------------------
# Tab 3 — Probability Calculator
# ---------------------------------------------------------------------------
with tab3:
    st.subheader("Basic, Joint & Conditional Probability")

    if "default" not in df.columns:
        st.warning("No `default` column found — probability section needs the target column.")
    else:
        p_default = df["default"].mean()
        p_non_default = 1 - p_default

        c1, c2 = st.columns(2)
        c1.metric("P(default)", f"{p_default:.4f} ({p_default*100:.2f}%)")
        c2.metric("P(non-default)", f"{p_non_default:.4f} ({p_non_default*100:.2f}%)")

        st.markdown("**Joint probability** — P(default ∩ a selected categorical condition)")
        cat_cols = [c for c in ["SEX", "EDUCATION", "MARRIAGE"] if c in df.columns]
        if cat_cols:
            jc1, jc2 = st.columns(2)
            cat_var = jc1.selectbox("Categorical variable", cat_cols)
            cat_val = jc2.selectbox("Value", sorted(df[cat_var].dropna().unique().tolist()))
            p_joint = ((df["default"] == 1) & (df[cat_var] == cat_val)).mean()
            st.metric(f"P(default ∩ {cat_var} = {cat_val})", f"{p_joint:.4f} ({p_joint*100:.2f}%)")

        st.markdown("**Conditional probability** — P(default | prior payment delay)")
        delay_cols = [c for c in ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"] if c in df.columns]
        if delay_cols:
            threshold = st.slider("Delay threshold (PAY_x > threshold counts as a delay)", 0, 3, 0)
            has_delay = (df[delay_cols] > threshold).any(axis=1)
            if has_delay.sum() > 0:
                p_cond = df.loc[has_delay, "default"].mean()
                st.metric("P(default | delay)", f"{p_cond:.4f} ({p_cond*100:.2f}%)")

        st.subheader("Bernoulli & Binomial Distributions")
        bc1, bc2 = st.columns(2)
        with bc1:
            st.write("**Bernoulli (single client default indicator)**")
            st.write(f"E[X] = {p_default:.4f}")
            st.write(f"Var(X) = {p_default*p_non_default:.4f}")
        with bc2:
            n_binom = st.number_input("Binomial sample size (n)", min_value=1, value=100, step=1)
            k_max = st.number_input("P(X ≤ k) — choose k", min_value=0, value=min(20, int(n_binom)), step=1)
            binom_exp = n_binom * p_default
            binom_var = n_binom * p_default * p_non_default
            binom_p = stats.binom.cdf(k_max, n=n_binom, p=p_default)
            st.write(f"E[X] = {binom_exp:.2f}, Var(X) = {binom_var:.2f}")
            st.write(f"P(X ≤ {k_max}) = {binom_p:.4f}")

        st.subheader("Normal Approximation")
        norm_var = st.selectbox(
            "Variable", [c for c in ["LIMIT_BAL"] + numeric_columns if c in df.columns], index=0
        )
        threshold_val = st.number_input(
            f"Evaluate P({norm_var} > threshold)", value=float(df[norm_var].mean())
        )
        mean_, std_ = df[norm_var].mean(), df[norm_var].std()
        p_upper = 1 - stats.norm.cdf(threshold_val, loc=mean_, scale=std_)
        st.metric(f"P({norm_var} > {threshold_val:,.0f})", f"{p_upper:.4f}")

# ---------------------------------------------------------------------------
# Tab 4 — Hypothesis Testing Lab
# ---------------------------------------------------------------------------
with tab4:
    st.subheader("Run a Hypothesis Test")

    alpha = st.selectbox("Significance level (alpha)", [0.01, 0.05, 0.10], index=1)

    test_choice = st.selectbox(
        "Test",
        [
            "One-Sample T-Test",
            "Independent Two-Sample T-Test (Welch)",
            "Chi-Square Test of Independence",
            "One-Way ANOVA",
            "Spearman Correlation",
        ],
    )

    def interpret(p_value, alpha, h0_text, h1_text):
        if p_value < alpha:
            st.error(f"**Reject H0** (p = {p_value:.4e} < α = {alpha}). {h1_text}")
        else:
            st.success(f"**Fail to reject H0** (p = {p_value:.4e} ≥ α = {alpha}). {h0_text}")

    if test_choice == "One-Sample T-Test":
        var = st.selectbox("Numeric variable", numeric_columns)
        mu0 = st.number_input("Hypothesized mean (μ₀)", value=float(df[var].mean()))
        t_stat, p_val = stats.ttest_1samp(df[var].dropna(), mu0)
        st.write(f"t = {t_stat:.4f}, p-value = {p_val:.4e}")
        interpret(
            p_val,
            alpha,
            f"No significant difference between the mean {var} and {mu0}.",
            f"The mean {var} is significantly different from {mu0}.",
        )

    elif test_choice == "Independent Two-Sample T-Test (Welch)":
        if "default" not in df.columns:
            st.warning("Needs a `default` column to form the two groups.")
        else:
            var = st.selectbox("Numeric variable", numeric_columns, key="t2_var")
            g1 = df.loc[df["default"] == 1, var].dropna()
            g0 = df.loc[df["default"] == 0, var].dropna()
            t_stat, p_val = stats.ttest_ind(g1, g0, equal_var=False)
            st.write(f"Mean ({var} | default=1) = {g1.mean():,.2f}")
            st.write(f"Mean ({var} | default=0) = {g0.mean():,.2f}")
            st.write(f"t = {t_stat:.4f}, p-value = {p_val:.4e}")
            interpret(
                p_val,
                alpha,
                f"No significant difference in {var} between default and non-default clients.",
                f"Default and non-default clients have significantly different mean {var}.",
            )

    elif test_choice == "Chi-Square Test of Independence":
        if "default" not in df.columns:
            st.warning("Needs a `default` column.")
        else:
            cat_cols = [c for c in df.columns if c != "default" and df[c].nunique() <= 10]
            if not cat_cols:
                st.warning("No suitable categorical columns found.")
            else:
                cat_var = st.selectbox("Categorical variable", cat_cols)
                ct = pd.crosstab(df[cat_var], df["default"])
                chi2_stat, p_val, dof, expected = stats.chi2_contingency(ct)
                st.dataframe(ct, use_container_width=True)
                st.write(f"chi² = {chi2_stat:.4f}, dof = {dof}, p-value = {p_val:.4e}")
                interpret(
                    p_val,
                    alpha,
                    f"No significant association between {cat_var} and default.",
                    f"Significant association between {cat_var} and default.",
                )

    elif test_choice == "One-Way ANOVA":
        if "EDUCATION" not in df.columns:
            st.warning("Needs an `EDUCATION` column (or adapt the grouping variable).")
        else:
            var = st.selectbox("Numeric variable", numeric_columns, key="anova_var")
            group_col = st.selectbox(
                "Grouping variable", [c for c in df.columns if df[c].nunique() <= 10], index=0
            )
            groups = [g.dropna() for _, g in df.groupby(group_col)[var] if len(g.dropna()) > 1]
            if len(groups) < 2:
                st.warning("Need at least two non-empty groups.")
            else:
                f_stat, p_val = stats.f_oneway(*groups)
                st.write(f"F = {f_stat:.4f}, p-value = {p_val:.4e}")
                interpret(
                    p_val,
                    alpha,
                    f"No significant difference in mean {var} across {group_col} groups.",
                    f"At least one {group_col} group has a significantly different mean {var}.",
                )

    else:  # Spearman Correlation
        c1, c2 = st.columns(2)
        var_x = c1.selectbox("Variable X", numeric_columns, index=0)
        var_y = c2.selectbox(
            "Variable Y", numeric_columns, index=min(1, len(numeric_columns) - 1)
        )
        data = df[[var_x, var_y]].dropna()
        rho, p_val = stats.spearmanr(data[var_x], data[var_y])
        st.write(f"Spearman ρ = {rho:.4f}, p-value = {p_val:.4e}")
        interpret(
            p_val,
            alpha,
            f"No significant monotonic correlation between {var_x} and {var_y}.",
            f"Significant monotonic correlation between {var_x} and {var_y}.",
        )

st.sidebar.markdown("---")
st.sidebar.caption(
    "v2.0 GUI — companion to the statistical analysis notebook. "
    "Built with Streamlit."
)
