from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# -----------------------------------------------------------------------------
# 0. Setup — adapted from the supplied notebook, retaining its names/settings.
# -----------------------------------------------------------------------------
SEED = 42
np.random.seed(SEED)
warnings.filterwarnings("ignore", category=FutureWarning)

st.set_page_config(
    page_title="Car Price Analytics",
    page_icon="🚘",
    layout="wide",
)

DATA_DIR = Path(__file__).parent / "data"
CSV_PATH = DATA_DIR / "CarPrice_Assignment_edited.csv"
DICT_PATH = DATA_DIR / "Data Dictionary - carprices.xlsx"

# Keep the notebook's fallback locations for local/Jupyter-style execution.
if not CSV_PATH.exists():
    CSV_PATH = Path.cwd() / "CarPrice_Assignment_edited.csv"
if not DICT_PATH.exists():
    DICT_PATH = Path.cwd() / "Data Dictionary - carprices.xlsx"
if not CSV_PATH.exists():
    CSV_PATH = Path("/mnt/data/CarPrice_Assignment_edited.csv")
if not DICT_PATH.exists():
    DICT_PATH = Path("/mnt/data/Data Dictionary - carprices.xlsx")

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["axes.labelsize"] = 11

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1600px;}
    [data-testid="stMetric"] {background: rgba(128,128,128,.07); padding: 12px 14px; border-radius: 10px;}
    </style>
    """,
    unsafe_allow_html=True,
)


def show_figure(fig):
    """Render a Matplotlib/Seaborn figure and release its resources."""
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


@st.cache_data

def load_source_data(csv_path: str, dict_path: str):
    df_raw = pd.read_csv(csv_path)
    dictionary_raw = pd.read_excel(dict_path, header=None)
    return df_raw, dictionary_raw


if not CSV_PATH.exists() or not DICT_PATH.exists():
    st.error(
        "Could not locate the project data files. Expected both files in the "
        "app's data/ directory, the current working directory, or /mnt/data."
    )
    st.code(f"CSV: {CSV_PATH}\nDictionary: {DICT_PATH}")
    st.stop()

try:
    df_raw, dictionary_raw = load_source_data(str(CSV_PATH), str(DICT_PATH))
except Exception as exc:
    st.error(f"Could not load project data: {exc}")
    st.stop()

# -----------------------------------------------------------------------------
# 1. Dataset overview and feature classification.
# -----------------------------------------------------------------------------
feature_types = {
    "Identifier": ["car_ID"],
    "Ordinal": ["symboling", "cylindernumber"],
    "Binary": ["fueltype", "aspiration", "doornumber", "enginelocation"],
    "Nominal": ["CarName", "carbody", "drivewheel", "enginetype", "fuelsystem"],
    "Numerical continuous": [
        "wheelbase", "carlength", "carwidth", "carheight", "boreratio",
        "stroke", "compressionratio", "highwaympg", "price",
    ],
    "Numerical discrete": ["curbweight", "enginesize", "horsepower", "peakrpm", "citympg"],
}

classification = pd.DataFrame(
    [(kind, col) for kind, cols in feature_types.items() for col in cols],
    columns=["Type", "Feature"],
)
classification = classification.sort_values(["Type", "Feature"]).reset_index(drop=True)
classified = set(classification.Feature)
unclassified_columns = sorted(set(df_raw.columns) - classified)
duplicate_classifications = classification.Feature[classification.Feature.duplicated()].tolist()

# -----------------------------------------------------------------------------
# 2. Data quality and cleaning — preserve notebook variables and methodology.
# -----------------------------------------------------------------------------
missing_report = pd.DataFrame(
    {
        "missing_count": df_raw.isna().sum(),
        "missing_percent": df_raw.isna().mean() * 100,
    }
).sort_values("missing_count", ascending=False)

duplicate_full_mask = df_raw.duplicated(keep="first")
duplicate_without_id_mask = df_raw.drop(columns=["car_ID"]).duplicated(keep="first")

df_dedup = df_raw.drop_duplicates(
    subset=df_raw.columns.drop("car_ID"), keep="first"
).copy()

brand_corrections = {
    "maxda": "mazda",
    "vw": "volkswagen",
    "vokswagen": "volkswagen",
    "toyouta": "toyota",
    "porcshce": "porsche",
    "nissan": "nissan",
}


def extract_brand(name):
    if pd.isna(name):
        return np.nan
    first = str(name).strip().split()[0].lower()
    return brand_corrections.get(first, first)


df_dedup["brand"] = df_dedup["CarName"].apply(extract_brand)

raw_brand_tokens = (
    df_dedup["CarName"].str.strip().str.split().str[0].str.lower().value_counts()
)
normalized_brand_counts = df_dedup["brand"].value_counts()

df_clean = df_dedup.copy()
missing_fill_log = []
for col in df_clean.columns:
    n_missing = int(df_clean[col].isna().sum())
    if n_missing == 0:
        continue
    if pd.api.types.is_numeric_dtype(df_clean[col]):
        fill_value = df_clean[col].median()
        method = "median"
    else:
        modes = df_clean[col].mode(dropna=True)
        fill_value = modes.iloc[0] if len(modes) else ""
        method = "mode"
    df_clean[col] = df_clean[col].fillna(fill_value)
    missing_fill_log.append(
        {
            "column": col,
            "missing_before": n_missing,
            "method": method,
            "fill_value": fill_value,
        }
    )

missing_fill_log_df = pd.DataFrame(missing_fill_log)
numeric_cols_all = df_clean.select_dtypes(include=np.number).columns.tolist()

logical_checks = {
    "price <= 0": df_clean["price"] <= 0,
    "wheelbase <= 0": df_clean["wheelbase"] <= 0,
    "carlength <= 0": df_clean["carlength"] <= 0,
    "carwidth <= 0": df_clean["carwidth"] <= 0,
    "carheight <= 0": df_clean["carheight"] <= 0,
    "curbweight <= 0": df_clean["curbweight"] <= 0,
    "enginesize <= 0": df_clean["enginesize"] <= 0,
    "horsepower <= 0": df_clean["horsepower"] <= 0,
    "peakrpm <= 0": df_clean["peakrpm"] <= 0,
    "citympg <= 0": df_clean["citympg"] <= 0,
    "highwaympg <= 0": df_clean["highwaympg"] <= 0,
}
logical_report = pd.DataFrame(
    [{"check": key, "count": int(value.sum())} for key, value in logical_checks.items()]
)

# -----------------------------------------------------------------------------
# 3. Descriptive statistics, covariance, correlation and distribution shape.
# -----------------------------------------------------------------------------
numeric_df = df_clean.select_dtypes(include=np.number).drop(
    columns=["car_ID"], errors="ignore"
)
stat_table = pd.DataFrame(index=numeric_df.columns)
stat_table["mean"] = numeric_df.mean()
stat_table["median"] = numeric_df.median()
stat_table["mode"] = numeric_df.mode().iloc[0]
stat_table["variance"] = numeric_df.var()
stat_table["std"] = numeric_df.std()
stat_table["min"] = numeric_df.min()
stat_table["Q1"] = numeric_df.quantile(.25)
stat_table["Q2"] = numeric_df.quantile(.50)
stat_table["Q3"] = numeric_df.quantile(.75)
stat_table["max"] = numeric_df.max()

covariance_matrix = numeric_df.cov()
correlation_matrix = numeric_df.corr(method="pearson")
distribution_cols = ["price", "horsepower", "enginesize", "citympg"]
skew_table = pd.DataFrame(
    {
        "skewness": numeric_df.skew(),
        "interpretation": numeric_df.skew().apply(
            lambda x: "right-skewed"
            if x > .5
            else ("left-skewed" if x < -.5 else "approximately symmetric")
        ),
    }
).sort_values("skewness", key=lambda s: s.abs(), ascending=False)

# -----------------------------------------------------------------------------
# 4. Exploratory data analysis.
# -----------------------------------------------------------------------------
brand_counts = df_clean["brand"].value_counts().sort_values(ascending=False)
box_cols = ["price", "horsepower", "enginesize", "curbweight", "citympg", "highwaympg"]
technical_pairs = [
    ("horsepower", "enginesize"),
    ("curbweight", "enginesize"),
    ("citympg", "horsepower"),
]
pair_cols = ["price", "enginesize", "horsepower", "curbweight", "carwidth"]
pair_df = df_clean[pair_cols].copy()

# -----------------------------------------------------------------------------
# 5. Price relationships, sensitivity analysis and categorical tests.
# -----------------------------------------------------------------------------
price_correlations = (
    correlation_matrix["price"].drop("price").sort_values(
        key=lambda s: s.abs(), ascending=False
    )
)
price_corr_table = pd.DataFrame(
    {
        "Pearson_r": price_correlations,
        "abs_r": price_correlations.abs(),
        "direction": price_correlations.apply(
            lambda x: "positive" if x > 0 else "negative"
        ),
        "strength": price_correlations.abs().apply(
            lambda x: "very weak"
            if x < .2
            else (
                "weak"
                if x < .4
                else (
                    "moderate"
                    if x < .6
                    else ("strong" if x < .8 else "very strong")
                )
            )
        ),
    }
)
top_features = price_correlations.abs().head(5).index.tolist()

suspect_price_mask = df_clean["price"] > 100000
df_sensitivity = df_clean.loc[~suspect_price_mask].copy()
corr_all = (
    df_clean.select_dtypes(include=np.number)
    .drop(columns=["car_ID"], errors="ignore")
    .corr()["price"].drop("price")
)
corr_sens = (
    df_sensitivity.select_dtypes(include=np.number)
    .drop(columns=["car_ID"], errors="ignore")
    .corr()["price"].drop("price")
)
sensitivity_corr = pd.concat(
    [corr_all.rename("with_suspect"), corr_sens.rename("without_suspect")], axis=1
)
sensitivity_corr["change"] = (
    sensitivity_corr["without_suspect"] - sensitivity_corr["with_suspect"]
)
sensitivity_corr["abs_without"] = sensitivity_corr["without_suspect"].abs()

brand_price_stats = (
    df_clean.groupby("brand")["price"]
    .agg(count="count", mean="mean", median="median", std="std")
    .sort_values("mean", ascending=False)
)
brand_price_plot = brand_price_stats[brand_price_stats["count"] >= 3].sort_values(
    "mean", ascending=False
)

categorical_features = [
    "fueltype", "aspiration", "doornumber", "carbody", "drivewheel",
    "enginelocation", "enginetype", "cylindernumber", "fuelsystem", "brand",
]
kruskal_results = []
for feature in categorical_features:
    groups = [
        group["price"].values
        for _, group in df_clean.groupby(feature)
        if len(group) >= 2
    ]
    if len(groups) >= 2:
        h, p = stats.kruskal(*groups)
        kruskal_results.append(
            {
                "feature": feature,
                "groups_used": len(groups),
                "H_statistic": h,
                "p_value": p,
                "significant_at_0.05": p < .05,
            }
        )
kruskal_table = pd.DataFrame(kruskal_results).sort_values("p_value")

# -----------------------------------------------------------------------------
# 6. IQR outlier analysis. Flagged rows are not deleted from df_clean.
# -----------------------------------------------------------------------------
outlier_features = ["price", "horsepower", "enginesize", "curbweight"]
outlier_results = []
outlier_masks = {}
for feature in outlier_features:
    q1 = df_clean[feature].quantile(.25)
    q3 = df_clean[feature].quantile(.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    mask = (df_clean[feature] < lower) | (df_clean[feature] > upper)
    outlier_masks[feature] = mask
    s = df_clean.loc[~mask, feature]
    outlier_results.append(
        {
            "feature": feature,
            "Q1": q1,
            "Q3": q3,
            "IQR": iqr,
            "lower_bound": lower,
            "upper_bound": upper,
            "outlier_count": int(mask.sum()),
            "outlier_percent": mask.mean() * 100,
            "mean_before": df_clean[feature].mean(),
            "std_before": df_clean[feature].std(),
            "mean_after_removing_outliers": s.mean(),
            "std_after_removing_outliers": s.std(),
        }
    )
outlier_table = pd.DataFrame(outlier_results).set_index("feature")

# -----------------------------------------------------------------------------
# 7. Bonus: fuel economy, value ranking and PCA.
# -----------------------------------------------------------------------------
bonus_corr = df_clean[
    ["enginesize", "horsepower", "citympg", "highwaympg"]
].corr()

candidate = df_clean[
    [
        "car_ID", "CarName", "brand", "price", "horsepower", "enginesize",
        "curbweight", "citympg", "highwaympg",
    ]
].copy()
candidate["power_rank"] = candidate["horsepower"].rank(pct=True)
candidate["engine_rank"] = candidate["enginesize"].rank(pct=True)
candidate["price_affordability_rank"] = 1 - candidate["price"].rank(pct=True)
candidate["value_score"] = (
    candidate["power_rank"]
    + candidate["engine_rank"]
    + candidate["price_affordability_rank"]
) / 3

pca_features = df_clean.select_dtypes(include=np.number).drop(
    columns=["car_ID", "price"], errors="ignore"
)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(pca_features)
pca_model = PCA()
pca_model.fit(X_scaled)
explained = pca_model.explained_variance_ratio_
cumulative = np.cumsum(explained)
components_90 = int(np.argmax(cumulative >= .90) + 1)
components_95 = int(np.argmax(cumulative >= .95) + 1)
pca_summary = pd.DataFrame(
    {
        "component": [f"PC{i + 1}" for i in range(len(explained))],
        "explained_variance_ratio": explained,
        "cumulative_variance": cumulative,
    }
)
loadings = pd.DataFrame(
    pca_model.components_[:components_90].T,
    index=pca_features.columns,
    columns=[f"PC{i + 1}" for i in range(components_90)],
)

# -----------------------------------------------------------------------------
# Streamlit UI: each tab presents the corresponding notebook code-piece output.
# -----------------------------------------------------------------------------
st.title("🚘 Car Price Analytics")
st.caption("Interactive implementation of the supplied Car Price Data Mining notebook")
st.markdown(
    "This application preserves the notebook's data preparation, statistical "
    "methods, thresholds, variables and analytical outputs. The UI organizes "
    "the notebook sections into navigable tabs."
)

with st.sidebar:
    st.header("Analysis controls")
    st.caption("The source dataset remains unchanged. The high-price record is only excluded in the sensitivity analysis.")
    st.metric("Original records", f"{df_raw.shape[0]:,}")
    st.metric("Cleaned records", f"{len(df_clean):,}")
    st.metric("Brands", f"{df_clean['brand'].nunique():,}")
    st.divider()
    st.write("**Source files**")
    st.caption(str(CSV_PATH.name))
    st.caption(str(DICT_PATH.name))

# Notebook setup / overview
st.subheader("Project setup and dataset overview")
k1, k2, k3, k4 = st.columns(4)
k1.metric("Rows", f"{df_raw.shape[0]:,}")
k2.metric("Columns", f"{df_raw.shape[1]:,}")
k3.metric("Missing cells", f"{int(df_raw.isna().sum().sum()):,}")
k4.metric("Price median", f"{df_clean['price'].median():,.2f}")
with st.expander("Dataset inspection — column names, dtypes, first/last rows and info", expanded=False):
    st.write("**Column names**")
    st.code(repr(df_raw.columns.tolist()))
    st.write("**Data types**")
    st.dataframe(df_raw.dtypes.to_frame("dtype"), use_container_width=True)
    st.write("**First five records**")
    st.dataframe(df_raw.head(), use_container_width=True, hide_index=True)
    st.write("**Last five records**")
    st.dataframe(df_raw.tail(), use_container_width=True, hide_index=True)
    st.write("**DataFrame info**")
    info_df = pd.DataFrame({"column": df_raw.columns, "non_null": df_raw.notna().sum().values, "dtype": df_raw.dtypes.astype(str).values})
    st.dataframe(info_df, use_container_width=True, hide_index=True)

tabs = st.tabs(
    [
        "Feature types", "Data quality & cleaning", "Descriptive statistics",
        "Distributions", "Exploratory analysis", "Price relationships",
        "Categorical tests", "IQR outliers", "Bonus analysis", "PCA",
        "Data dictionary", "Final summary",
    ]
)

with tabs[0]:
    st.subheader("Feature classification")
    st.dataframe(classification, use_container_width=True, hide_index=True)
    c1, c2 = st.columns(2)
    c1.metric("Unclassified columns", len(unclassified_columns))
    c2.metric("Repeated classifications", len(duplicate_classifications))
    st.write("**Unclassified:**", unclassified_columns if unclassified_columns else "None")
    st.write("**Columns classified more than once:**", duplicate_classifications if duplicate_classifications else "None")

with tabs[1]:
    st.subheader("Missing values in source data")
    st.dataframe(missing_report, use_container_width=True)
    st.metric("Total missing cells", int(df_raw.isna().sum().sum()))
    st.divider()
    st.subheader("Duplicate detection")
    c1, c2 = st.columns(2)
    c1.metric("Exact duplicate rows", int(duplicate_full_mask.sum()))
    c2.metric("Duplicates ignoring car_ID", int(duplicate_without_id_mask.sum()))
    if duplicate_without_id_mask.any():
        st.dataframe(
            df_raw.loc[duplicate_without_id_mask, ["car_ID", "CarName", "price"]],
            use_container_width=True,
            hide_index=True,
        )
    st.metric("Rows after duplicate removal", len(df_dedup))
    st.divider()
    st.subheader("Brand extraction and normalization")
    c1, c2 = st.columns(2)
    with c1:
        st.write("**Raw brand tokens**")
        st.dataframe(raw_brand_tokens.rename("count"), use_container_width=True)
    with c2:
        st.write("**Normalized brand counts**")
        st.dataframe(normalized_brand_counts.rename("count"), use_container_width=True)
    st.divider()
    st.subheader("Missing-value imputation log")
    st.dataframe(missing_fill_log_df, use_container_width=True, hide_index=True)
    st.metric("Missing after imputation", int(df_clean.isna().sum().sum()))
    st.metric("Rows retained after cleaning", len(df_clean))
    st.divider()
    st.subheader("Logical range checks")
    st.dataframe(logical_report, use_container_width=True, hide_index=True)
    st.write("**Most expensive observations**")
    st.dataframe(
        df_clean.nlargest(10, "price")[["car_ID", "CarName", "brand", "price", "horsepower", "enginesize", "curbweight"]],
        use_container_width=True,
        hide_index=True,
    )
    st.write("Price maximum:", f"{df_clean['price'].max():,.2f}", "| Price median:", f"{df_clean['price'].median():,.2f}")
    if suspect_price_mask.any():
        st.warning(
            f"Suspected extreme-price observations (price > 100,000): {int(suspect_price_mask.sum())}. "
            "These records are flagged for sensitivity analysis, not automatically corrected or deleted."
        )
        st.dataframe(df_clean.loc[suspect_price_mask, ["car_ID", "CarName", "price", "horsepower", "enginesize", "curbweight"]], use_container_width=True, hide_index=True)

with tabs[2]:
    st.subheader("Descriptive statistics")
    st.dataframe(stat_table.round(3), use_container_width=True)
    c1, c2 = st.columns(2)
    with c1:
        st.write("**Covariance matrix**")
        st.dataframe(covariance_matrix.round(3), use_container_width=True)
    with c2:
        st.write("**Pearson correlation matrix**")
        st.dataframe(correlation_matrix.round(3), use_container_width=True)

with tabs[3]:
    st.subheader("Feature distributions and skewness")
    selected_distributions = st.multiselect(
        "Notebook distribution features", distribution_cols, default=distribution_cols
    )
    if selected_distributions:
        fig, axes = plt.subplots(2, 2, figsize=(14, 9))
        axes_flat = axes.flat
        for ax, col in zip(axes_flat, selected_distributions):
            sns.histplot(df_clean[col], kde=True, ax=ax, color="steelblue")
            skew_value = df_clean[col].skew()
            ax.set_title(f"{col} | skewness={skew_value:.2f}")
            ax.set_xlabel(col)
        for ax in list(axes_flat)[len(selected_distributions):]:
            ax.set_visible(False)
        fig.tight_layout()
        show_figure(fig)
    st.write("**Skewness table**")
    st.dataframe(skew_table.round(3), use_container_width=True)

with tabs[4]:
    st.subheader("Number of cars by brand")
    fig, ax = plt.subplots(figsize=(14, 6))
    sns.barplot(x=brand_counts.index, y=brand_counts.values, color="steelblue", ax=ax)
    ax.set_title("Number of Cars by Brand")
    ax.set_xlabel("Brand")
    ax.set_ylabel("Number of observations")
    ax.tick_params(axis="x", rotation=65)
    fig.tight_layout()
    show_figure(fig)
    c1, c2 = st.columns(2)
    with c1:
        st.write("**Top 5 brands by count**")
        st.dataframe(brand_counts.head(5).rename("count"), use_container_width=True)
    with c2:
        st.write("**Least represented brands**")
        st.dataframe(brand_counts.tail(5).rename("count"), use_container_width=True)
    st.divider()
    st.subheader("Box plots")
    selected_box_cols = st.multiselect("Features", box_cols, default=box_cols)
    if selected_box_cols:
        n = len(selected_box_cols)
        fig, axes = plt.subplots(1, n, figsize=(max(5 * n, 8), 5), squeeze=False)
        for ax, col in zip(axes.flat, selected_box_cols):
            sns.boxplot(y=df_clean[col], ax=ax, color="steelblue")
            ax.set_title(f"Box Plot: {col}")
        fig.tight_layout()
        show_figure(fig)
    st.divider()
    st.subheader("Technical feature relationships")
    selected_pairs = st.multiselect(
        "Technical pairs (x, y)", technical_pairs, default=technical_pairs,
        format_func=lambda pair: f"{pair[1]} vs {pair[0]}",
    )
    if selected_pairs:
        fig, axes = plt.subplots(1, len(selected_pairs), figsize=(6 * len(selected_pairs), 5), squeeze=False)
        for ax, (x, y) in zip(axes.flat, selected_pairs):
            sns.scatterplot(data=df_clean, x=x, y=y, hue="fueltype", ax=ax, alpha=.8, palette="deep")
            ax.set_title(f"{y} vs {x}")
        fig.tight_layout()
        show_figure(fig)
        st.dataframe(
            pd.DataFrame([{"x": x, "y": y, "Pearson r": df_clean[x].corr(df_clean[y])} for x, y in selected_pairs]),
            use_container_width=True,
            hide_index=True,
        )
    st.divider()
    st.subheader("Correlation heatmap")
    fig, ax = plt.subplots(figsize=(14, 11))
    sns.heatmap(correlation_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=False, ax=ax)
    ax.set_title("Correlation Heatmap (numeric features)")
    fig.tight_layout()
    show_figure(fig)
    st.divider()
    st.subheader("Pair plot")
    pairplot = sns.pairplot(
        pair_df, diag_kind="hist", corner=True,
        plot_kws={"color": "steelblue"}, diag_kws={"color": "steelblue"},
    )
    st.pyplot(pairplot.fig, use_container_width=True)
    plt.close(pairplot.fig)

with tabs[5]:
    st.subheader("Pearson correlations with price")
    st.caption("Pearson correlation describes linear association; it does not establish causation.")
    st.dataframe(price_corr_table, use_container_width=True)
    st.write("**Top five by absolute Pearson correlation**")
    st.dataframe(price_corr_table.head(5), use_container_width=True)
    selected_top_features = st.multiselect(
        "Features to plot against price", price_correlations.index.tolist(),
        default=top_features[:3],
    )
    if selected_top_features:
        fig, axes = plt.subplots(1, len(selected_top_features), figsize=(6 * len(selected_top_features), 5), squeeze=False)
        for ax, feature in zip(axes.flat, selected_top_features):
            sns.regplot(
                data=df_clean, x=feature, y="price", ax=ax, color="steelblue",
                scatter_kws={"alpha": .7}, line_kws={"color": "red"},
            )
            ax.set_title(f"Price vs {feature} (r={df_clean[feature].corr(df_clean['price']):.3f})")
        fig.tight_layout()
        show_figure(fig)
    st.divider()
    st.subheader("Sensitivity analysis: suspected price record(s)")
    st.dataframe(
        df_clean.loc[suspect_price_mask, ["car_ID", "CarName", "price", "horsepower", "enginesize", "curbweight"]],
        use_container_width=True,
        hide_index=True,
    )
    st.dataframe(sensitivity_corr.sort_values("abs_without", ascending=False), use_container_width=True)
    st.caption("The without-suspect column excludes price > 100,000 only for sensitivity analysis; the source observations remain in df_clean.")
    st.divider()
    st.subheader("Mean car price by brand")
    st.dataframe(brand_price_stats, use_container_width=True)
    fig, ax = plt.subplots(figsize=(13, 6))
    sns.barplot(x=brand_price_plot.index, y=brand_price_plot["mean"], color="steelblue", ax=ax)
    ax.set_title("Mean Car Price by Brand (brands with at least 3 records)")
    ax.set_xlabel("Brand")
    ax.set_ylabel("Mean Price")
    ax.tick_params(axis="x", rotation=60)
    fig.tight_layout()
    show_figure(fig)
    c1, c2 = st.columns(2)
    c1.write("**Five highest mean-price brands (n ≥ 3)**")
    c1.dataframe(brand_price_plot.head(5), use_container_width=True)
    c2.write("**Five lowest mean-price brands (n ≥ 3)**")
    c2.dataframe(brand_price_plot.tail(5), use_container_width=True)

with tabs[6]:
    st.subheader("Kruskal–Wallis tests across categorical features")
    st.caption("Each group with at least two observations is included, matching the supplied notebook logic.")
    st.dataframe(kruskal_table, use_container_width=True, hide_index=True)
    st.divider()
    for feature in ["carbody", "drivewheel", "fueltype", "aspiration"]:
        with st.expander(f"Price distribution by {feature}", expanded=(feature == "carbody")):
            fig, ax = plt.subplots(figsize=(9, 5))
            sns.boxplot(data=df_clean, x=feature, y="price", color="steelblue", ax=ax)
            ax.set_title(f"Price distribution by {feature}")
            ax.tick_params(axis="x", rotation=25)
            fig.tight_layout()
            show_figure(fig)
            group_stats = (
                df_clean.groupby(feature)["price"]
                .agg(["count", "mean", "median"])
                .sort_values("mean", ascending=False)
            )
            st.dataframe(group_stats, use_container_width=True)

with tabs[7]:
    st.subheader("IQR outlier analysis")
    st.dataframe(outlier_table.round(3), use_container_width=True)
    st.info("IQR flags statistical extremes, not necessarily errors. No flagged rows are automatically removed from df_clean.")
    for feature in outlier_features:
        with st.expander(f"Inspect outliers: {feature}", expanded=(feature == "price")):
            fig, ax = plt.subplots(figsize=(8, 4))
            sns.boxplot(x=df_clean[feature], color="steelblue", ax=ax)
            ax.set_title(f"IQR Outlier Check: {feature}")
            fig.tight_layout()
            show_figure(fig)
            outlier_display_cols = list(dict.fromkeys(["car_ID", "CarName", feature, "price"]))
            st.dataframe(
                df_clean.loc[outlier_masks[feature], outlier_display_cols].sort_values(feature),
                use_container_width=True,
                hide_index=True,
            )

with tabs[8]:
    st.subheader("Fuel economy, engine size and horsepower")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    sns.scatterplot(data=df_clean, x="enginesize", y="horsepower", hue="fueltype", ax=axes[0], palette="deep")
    axes[0].set_title("Engine Size vs Horsepower")
    sns.scatterplot(data=df_clean, x="horsepower", y="citympg", hue="fueltype", ax=axes[1], palette="deep")
    axes[1].set_title("Horsepower vs City MPG")
    sns.scatterplot(data=df_clean, x="enginesize", y="highwaympg", hue="fueltype", ax=axes[2], palette="deep")
    axes[2].set_title("Engine Size vs Highway MPG")
    fig.tight_layout()
    show_figure(fig)
    st.write("**Bonus feature correlation matrix**")
    st.dataframe(bonus_corr.round(3), use_container_width=True)
    st.divider()
    st.subheader("Relatively affordable cars with desirable technical specifications")
    st.caption("Higher horsepower and engine-size percentile ranks plus a lower-price rank. This is exploratory, not a quality, safety or reliability score.")
    st.dataframe(candidate.sort_values("value_score", ascending=False).head(15), use_container_width=True, hide_index=True)

with tabs[9]:
    st.subheader("PCA on standardized numeric predictors")
    st.caption("car_ID and price are excluded. Predictors are standardized before PCA, as in the supplied script.")
    c1, c2 = st.columns(2)
    c1.metric("Components for ≥90% variance", components_90)
    c2.metric("Components for ≥95% variance", components_95)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(range(1, len(cumulative) + 1), cumulative, marker="o")
    ax.axhline(.90, linestyle="--", label="90%")
    ax.axhline(.95, linestyle="--", label="95%")
    ax.set_xlabel("Number of principal components")
    ax.set_ylabel("Cumulative explained variance")
    ax.set_title("PCA cumulative explained variance")
    ax.legend()
    ax.grid(True)
    fig.tight_layout()
    show_figure(fig)
    st.write("**PCA summary**")
    st.dataframe(pca_summary, use_container_width=True, hide_index=True)
    st.write("**Loadings for components retaining at least 90% variance**")
    st.dataframe(loadings, use_container_width=True)

with tabs[10]:
    st.subheader("Data dictionary")
    st.caption("Source: Data Dictionary - carprices.xlsx")
    st.dataframe(dictionary_raw, use_container_width=True, hide_index=True)
    st.subheader("Feature classification")
    st.dataframe(classification, use_container_width=True, hide_index=True)

with tabs[11]:
    st.subheader("FINAL DATA SUMMARY")
    summary_rows = [
        {"Metric": "Original rows", "Value": df_raw.shape[0]},
        {"Metric": "Original columns", "Value": df_raw.shape[1]},
        {"Metric": "Rows after deduplication", "Value": len(df_dedup)},
        {"Metric": "Rows removed as duplicates", "Value": len(df_raw) - len(df_dedup)},
        {"Metric": "Rows after missing-value treatment", "Value": len(df_clean)},
        {"Metric": "Missing cells after cleaning", "Value": int(df_clean.isna().sum().sum())},
        {"Metric": "Price mean", "Value": f"{df_clean['price'].mean():,.2f}"},
        {"Metric": "Price median", "Value": f"{df_clean['price'].median():,.2f}"},
        {"Metric": "Price standard deviation", "Value": f"{df_clean['price'].std():,.2f}"},
        {"Metric": "PCA components for 90%", "Value": components_90},
        {"Metric": "PCA components for 95%", "Value": components_95},
        {"Metric": "Suspected extreme-price records", "Value": int(suspect_price_mask.sum())},
    ]
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)
    st.write("**Top Pearson features (original cleaned observations)**")
    st.dataframe(price_corr_table.head(5), use_container_width=True)
    st.write("**Suspected extreme-price record(s)**")
    st.dataframe(
        df_clean.loc[suspect_price_mask, ["car_ID", "CarName", "price"]],
        use_container_width=True,
        hide_index=True,
    )

st.divider()
st.caption(
    "Car Price Data Mining Project · Streamlit implementation of the supplied "
    "notebook code pieces. Statistical outliers are flagged, not automatically removed."
)