
from pathlib import Path
import re
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

st.set_page_config(page_title="Car Price Analytics", page_icon="🚘", layout="wide")
DATA_DIR = Path(__file__).parent / "data"
CSV_PATH = DATA_DIR / "CarPrice_Assignment_edited.csv"
DICT_PATH = DATA_DIR / "Data Dictionary - carprices.xlsx"

st.markdown("""
<style>
.block-container {padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1500px;}
[data-testid="stMetric"] {background: rgba(128,128,128,.07); padding: 14px 16px; border-radius: 12px;}
section[data-testid="stSidebar"] {border-right: 1px solid rgba(128,128,128,.18);}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    raw = pd.read_csv(CSV_PATH)
    dictionary = pd.read_excel(DICT_PATH, header=None)
    # Notebook cleaning workflow: remove duplicates by all features except car_ID.
    dedup = raw.drop_duplicates(subset=raw.columns.drop("car_ID"), keep="first").copy()
    corrections = {"maxda":"mazda", "vw":"volkswagen", "vokswagen":"volkswagen",
                   "toyouta":"toyota", "porcshce":"porsche", "nissan":"nissan"}
    def extract_brand(name):
        if pd.isna(name): return np.nan
        first = str(name).strip().split()[0].lower()
        return corrections.get(first, first)
    dedup["brand"] = dedup["CarName"].apply(extract_brand)
    clean = dedup.copy()
    fill_log = []
    for col in clean.columns:
        n = int(clean[col].isna().sum())
        if not n: continue
        if pd.api.types.is_numeric_dtype(clean[col]):
            value, method = clean[col].median(), "median"
        else:
            modes = clean[col].mode(dropna=True)
            value, method = (modes.iloc[0], "mode") if len(modes) else ("", "mode")
        clean[col] = clean[col].fillna(value)
        fill_log.append({"column":col, "missing_before":n, "method":method, "fill_value":value})
    return raw, dedup, clean, pd.DataFrame(fill_log), dictionary

try:
    raw, dedup, df, fill_log, dictionary = load_data()
except Exception as exc:
    st.error(f"Could not load project data: {exc}")
    st.stop()

numeric = df.select_dtypes(include=np.number).drop(columns=["car_ID"], errors="ignore")
numeric_predictors = numeric.drop(columns=["price"], errors="ignore")
suspect_mask = df["price"] > 100000
sensitivity = df.loc[~suspect_mask].copy()
corr_all = numeric.corr()["price"].drop("price")
corr_without = sensitivity.select_dtypes(include=np.number).drop(columns=["car_ID"], errors="ignore").corr()["price"].drop("price")
sensitivity_corr = pd.concat([corr_all.rename("With flagged record"), corr_without.rename("Without flagged record")], axis=1)
sensitivity_corr["Absolute correlation (without)"] = sensitivity_corr["Without flagged record"].abs()
price_corr = corr_all.sort_values(key=lambda s: s.abs(), ascending=False)

st.title("🚘 Car Price Analytics")
st.caption("Interactive data-mining report · CarPrice_Assignment_edited.csv")
st.markdown("Explore the dataset, data quality, statistical structure, price relationships, outliers and PCA. The analysis follows the workflow and methodological notes embedded in the supplied project HTML.")

with st.sidebar:
    st.header("Analysis controls")
    st.caption("The original dataset is retained. The suspected extreme-price record is excluded only in the sensitivity view.")
    remove_suspect = st.toggle("Exclude price > 100,000 in price-focused charts", value=False)
    analysis_df = sensitivity if remove_suspect else df
    st.divider()
    st.metric("Rows in current view", f"{len(analysis_df):,}")
    st.metric("Brands", f"{df['brand'].nunique():,}")

# top-level KPI
k1,k2,k3,k4 = st.columns(4)
k1.metric("Original records", f"{len(raw):,}")
k2.metric("Cleaned records", f"{len(df):,}", f"{len(raw)-len(df)} removed as duplicates")
k3.metric("Missing cells after cleaning", f"{int(df.isna().sum().sum()):,}")
k4.metric("Median price", f"{df.price.median():,.0f}")

tabs = st.tabs(["Overview", "Data quality", "Statistical analysis", "Exploration", "Price drivers", "Outliers", "Bonus & PCA", "Data dictionary"])

with tabs[0]:
    st.subheader("Dataset at a glance")
    a,b = st.columns([1.25,1])
    with a:
        st.write("**Sample records**")
        st.dataframe(df.head(10), use_container_width=True, hide_index=True)
    with b:
        st.write("**Dataset dimensions**")
        st.metric("Rows × columns", f"{raw.shape[0]} × {raw.shape[1]}")
        st.metric("Numeric columns", len(raw.select_dtypes(include=np.number).columns))
        st.metric("Categorical columns", len(raw.select_dtypes(exclude=np.number).columns))
        st.write("**Price distribution**")
        fig=px.histogram(analysis_df, x="price", nbins=35, marginal="box", title="Car price distribution")
        st.plotly_chart(fig, use_container_width=True)
    st.info("Methodology: car_ID is an identifier and is excluded from numerical correlations. CarName is preserved; brand is derived from its first token and spelling variants are normalized.")

with tabs[1]:
    st.subheader("Data quality and preparation")
    l,r=st.columns(2)
    with l:
        miss=pd.DataFrame({"Missing count":raw.isna().sum(),"Missing %":raw.isna().mean()*100}).sort_values("Missing count",ascending=False).query("`Missing count` > 0")
        st.write("**Missing values in source data**")
        if miss.empty: st.success("No missing cells found in the source dataset.")
        else: st.dataframe(miss, use_container_width=True)
        st.write("**Imputation log**")
        st.dataframe(fill_log if not fill_log.empty else pd.DataFrame(columns=["column","missing_before","method","fill_value"]), use_container_width=True, hide_index=True)
    with r:
        full_dupes=int(raw.duplicated().sum())
        no_id_dupes=int(raw.drop(columns=["car_ID"]).duplicated().sum())
        st.metric("Exact duplicate rows",full_dupes)
        st.metric("Duplicates ignoring car_ID",no_id_dupes)
        st.metric("Rows after duplicate removal",len(dedup))
        checks={"price":df.price,"wheelbase":df.wheelbase,"carlength":df.carlength,"carwidth":df.carwidth,
                "carheight":df.carheight,"curbweight":df.curbweight,"enginesize":df.enginesize,
                "horsepower":df.horsepower,"peakrpm":df.peakrpm,"citympg":df.citympg,"highwaympg":df.highwaympg}
        logical=pd.DataFrame([{"Check":f"{col} <= 0","Count":int((series<=0).sum())} for col,series in checks.items()])
        st.write("**Logical range checks**")
        st.dataframe(logical,use_container_width=True,hide_index=True)
    st.write("**Most expensive observations**")
    st.dataframe(df.nlargest(10,"price")[["car_ID","CarName","brand","price","horsepower","enginesize","curbweight"]],use_container_width=True,hide_index=True)
    if suspect_mask.any():
        st.warning(f"Flagged observation(s): {int(suspect_mask.sum())} record(s) with price above 100,000. The HTML notebook identifies a Chevrolet Impala priced at 510,500 as suspicious. It is not automatically corrected or deleted.")

with tabs[2]:
    st.subheader("Descriptive statistics")
    stat=pd.DataFrame(index=numeric.columns)
    for name,fn in [("Mean",numeric.mean),("Median",numeric.median),("Mode",lambda:numeric.mode().iloc[0]),
                    ("Variance",numeric.var),("Std. deviation",numeric.std),("Min",numeric.min),
                    ("Q1",lambda:numeric.quantile(.25)),("Q2",lambda:numeric.quantile(.50)),
                    ("Q3",lambda:numeric.quantile(.75)),("Max",numeric.max)]:
        stat[name]=fn()
    st.dataframe(stat.round(3),use_container_width=True)
    st.subheader("Covariance and Pearson correlation")
    c1,c2=st.columns(2)
    with c1:
        st.write("Covariance")
        st.dataframe(numeric.cov().round(2),use_container_width=True)
    with c2:
        st.write("Pearson correlation")
        st.dataframe(numeric.corr().round(2),use_container_width=True)
    fig=px.imshow(numeric.corr(),text_auto=".2f",color_continuous_scale="RdBu_r",zmin=-1,zmax=1,title="Numeric feature correlation heatmap")
    st.plotly_chart(fig,use_container_width=True)
    st.subheader("Distribution shape and skewness")
    dist_cols=["price","horsepower","enginesize","citympg"]
    chosen=st.selectbox("Feature",dist_cols)
    fig=px.histogram(analysis_df,x=chosen,nbins=35,marginal="violin",title=f"{chosen} distribution")
    st.plotly_chart(fig,use_container_width=True)
    skew=pd.DataFrame({"Skewness":numeric.skew()})
    skew["Interpretation"]=skew["Skewness"].apply(lambda x:"Right-skewed" if x>.5 else ("Left-skewed" if x<-.5 else "Approximately symmetric"))
    st.dataframe(skew.sort_values("Skewness",key=lambda x:x.abs(),ascending=False).round(3),use_container_width=True)

with tabs[3]:
    st.subheader("Exploratory analysis")
    counts=df.brand.value_counts().rename_axis("Brand").reset_index(name="Cars")
    fig=px.bar(counts,x="Brand",y="Cars",title="Number of cars by brand",text="Cars")
    fig.update_layout(xaxis_tickangle=-55)
    st.plotly_chart(fig,use_container_width=True)
    st.caption("A higher observation count does not imply a higher average price.")
    b1,b2=st.columns(2)
    with b1:
        feature=st.selectbox("Box plot feature",["price","horsepower","enginesize","curbweight","citympg","highwaympg"],key="boxfeature")
        st.plotly_chart(px.box(df,y=feature,points="outliers",title=f"Box plot: {feature}"),use_container_width=True)
    with b2:
        x=st.selectbox("X feature",["horsepower","curbweight","citympg","enginesize"],index=0,key="scatterx")
        y=st.selectbox("Y feature",["enginesize","horsepower","highwaympg","citympg"],index=0,key="scattery")
        st.plotly_chart(px.scatter(df,x=x,y=y,color="fueltype",hover_data=["CarName"],title=f"{y} vs {x}"),use_container_width=True)
    pair_cols=["price","enginesize","horsepower","curbweight","carwidth"]
    st.plotly_chart(px.scatter_matrix(analysis_df[pair_cols],dimensions=pair_cols,color="brand",title="Pair plot: price and selected technical features"),use_container_width=True)

with tabs[4]:
    st.subheader("What is associated with price?")
    st.caption("Pearson correlation measures linear association, not causation, and is sensitive to extreme observations.")
    corr_view=analysis_df.select_dtypes(include=np.number).drop(columns=["car_ID"],errors="ignore").corr()["price"].drop("price").sort_values(key=lambda s:s.abs(),ascending=False)
    corr_table=pd.DataFrame({"Pearson r":corr_view,"Absolute r":corr_view.abs(),
        "Direction":corr_view.apply(lambda x:"Positive" if x>0 else "Negative"),
        "Strength":corr_view.abs().apply(lambda x:"Very weak" if x<.2 else ("Weak" if x<.4 else ("Moderate" if x<.6 else ("Strong" if x<.8 else "Very strong"))))})
    st.dataframe(corr_table.round(3),use_container_width=True)
    top=corr_view.abs().head(5).index.tolist()
    selected=st.multiselect("Features to plot against price",corr_view.index.tolist(),default=top[:3])
    if selected:
        fig=go.Figure()
        for feature in selected:
            fig.add_trace(go.Scatter(x=analysis_df[feature],y=analysis_df["price"],mode="markers",name=feature))
        fig.update_layout(title="Selected features vs price",xaxis_title="Feature value",yaxis_title="Price")
        st.plotly_chart(fig,use_container_width=True)
    st.subheader("Sensitivity check: flagged high-price record(s)")
    st.dataframe(sensitivity_corr.drop(columns=["Absolute correlation (without)"]).sort_values("Without flagged record",key=lambda s:s.abs(),ascending=False).round(3),use_container_width=True)
    st.caption("The second column excludes observations with price > 100,000. This is a sensitivity check, not a claim that the record is erroneous.")
    st.subheader("Mean price by brand")
    brand_stats=df.groupby("brand")["price"].agg(count="count",mean="mean",median="median",std="std").sort_values("mean",ascending=False)
    min_n=st.slider("Minimum cars per brand",1,10,3)
    eligible=brand_stats[brand_stats["count"]>=min_n].reset_index().sort_values("mean",ascending=False)
    st.dataframe(eligible.round(2),use_container_width=True,hide_index=True)
    st.plotly_chart(px.bar(eligible,x="brand",y="mean",hover_data=["count","median"],title=f"Mean price by brand (at least {min_n} records)"),use_container_width=True)
    st.subheader("Categorical features and price distributions")
    cat=st.selectbox("Categorical feature",["carbody","drivewheel","fueltype","aspiration","brand","enginetype","fuelsystem","cylindernumber"])
    groups=[g["price"].values for _,g in df.groupby(cat) if len(g)>=2]
    if len(groups)>=2:
        h,pval=stats.kruskal(*groups)
        st.metric("Kruskal–Wallis p-value",f"{pval:.5g}")
        st.caption(f"H statistic = {h:.3f}. A p-value below 0.05 indicates evidence of distribution differences among the included groups; it does not measure effect size or establish causality.")
    st.plotly_chart(px.box(df,x=cat,y="price",points="outliers",title=f"Price by {cat}"),use_container_width=True)

with tabs[5]:
    st.subheader("IQR outlier analysis")
    features=["price","horsepower","enginesize","curbweight"]
    rows=[]
    for col in features:
        q1,q3=df[col].quantile([.25,.75]); iqr=q3-q1
        lo,hi=q1-1.5*iqr,q3+1.5*iqr
        mask=(df[col]<lo)|(df[col]>hi)
        kept=df.loc[~mask,col]
        rows.append({"Feature":col,"Q1":q1,"Q3":q3,"IQR":iqr,"Lower bound":lo,"Upper bound":hi,
                     "Outliers":int(mask.sum()),"Outlier %":mask.mean()*100,
                     "Mean before":df[col].mean(),"Std before":df[col].std(),
                     "Mean without":kept.mean(),"Std without":kept.std()})
    out=pd.DataFrame(rows).set_index("Feature")
    st.dataframe(out.round(3),use_container_width=True)
    selected=st.selectbox("Inspect outliers for",features)
    q1,q3=df[selected].quantile([.25,.75]); iqr=q3-q1
    mask=(df[selected]<q1-1.5*iqr)|(df[selected]>q3+1.5*iqr)
    st.plotly_chart(px.box(df,x=selected,points="all",title=f"IQR outlier inspection: {selected}"),use_container_width=True)
    st.dataframe(df.loc[mask,["car_ID","CarName",selected,"price"]].sort_values(selected),use_container_width=True,hide_index=True)
    st.info("IQR flags statistical extremes, not necessarily errors. The notebook evaluates each feature independently; it does not remove all flagged rows from the dataset.")

with tabs[6]:
    st.subheader("Bonus analysis")
    st.write("**Fuel economy, engine size and power**")
    fig=px.scatter(df,x="enginesize",y="horsepower",color="fueltype",hover_data=["CarName"],title="Engine size vs horsepower")
    st.plotly_chart(fig,use_container_width=True)
    st.plotly_chart(px.scatter(df,x="horsepower",y="citympg",color="fueltype",title="Horsepower vs city MPG"),use_container_width=True)
    st.plotly_chart(px.scatter(df,x="enginesize",y="highwaympg",color="fueltype",title="Engine size vs highway MPG"),use_container_width=True)
    st.dataframe(df[["enginesize","horsepower","citympg","highwaympg"]].corr().round(3),use_container_width=True)
    st.subheader("Relatively affordable cars with desirable technical specifications")
    candidate=df[["car_ID","CarName","brand","price","horsepower","enginesize","curbweight","citympg","highwaympg"]].copy()
    candidate["power_rank"]=candidate["horsepower"].rank(pct=True)
    candidate["engine_rank"]=candidate["enginesize"].rank(pct=True)
    candidate["price_affordability_rank"]=1-candidate["price"].rank(pct=True)
    candidate["value_score"]=(candidate["power_rank"]+candidate["engine_rank"]+candidate["price_affordability_rank"])/3
    st.caption("Exploratory ranking: higher horsepower and engine size ranks plus a lower-price rank. It is not a measure of vehicle quality, safety or reliability.")
    st.dataframe(candidate.sort_values("value_score",ascending=False).head(15).round(3),use_container_width=True,hide_index=True)
    st.subheader("PCA on standardized numeric predictors")
    X=numeric_predictors.copy()
    scaled=StandardScaler().fit_transform(X)
    model=PCA().fit(scaled)
    explained=model.explained_variance_ratio_
    cumulative=np.cumsum(explained)
    p90=int(np.argmax(cumulative>=.90)+1)
    p95=int(np.argmax(cumulative>=.95)+1)
    pca_table=pd.DataFrame({"Component":[f"PC{i+1}" for i in range(len(explained))],
                            "Explained variance":explained,"Cumulative variance":cumulative})
    m1,m2=st.columns(2); m1.metric("Components for ≥90%",p90); m2.metric("Components for ≥95%",p95)
    st.plotly_chart(px.line(pca_table,x="Component",y="Cumulative variance",markers=True,title="PCA cumulative explained variance"),use_container_width=True)
    st.dataframe(pca_table.round(4),use_container_width=True,hide_index=True)
    loadings=pd.DataFrame(model.components_[:p90].T,index=X.columns,columns=[f"PC{i+1}" for i in range(p90)])
    st.write("Loadings for components retaining at least 90% variance")
    st.dataframe(loadings.round(3),use_container_width=True)

with tabs[7]:
    st.subheader("Data dictionary")
    st.caption("Source: Data Dictionary - carprices.xlsx supplied with this project.")
    # Render source workbook rows as-is, omitting completely empty columns.
    dictionary_view=dictionary.dropna(axis=1,how="all").dropna(axis=0,how="all")
    st.dataframe(dictionary_view, use_container_width=True, hide_index=True)
    st.subheader("Feature classification used by the notebook")
    feature_types={
        "Identifier":["car_ID"],
        "Ordinal":["symboling","cylindernumber"],
        "Binary":["fueltype","aspiration","doornumber","enginelocation"],
        "Nominal":["CarName","carbody","drivewheel","enginetype","fuelsystem"],
        "Numerical continuous":["wheelbase","carlength","carwidth","carheight","boreratio","stroke","compressionratio","highwaympg","price"],
        "Numerical discrete":["curbweight","enginesize","horsepower","peakrpm","citympg"],
    }
    class_df=pd.DataFrame([(kind,col) for kind,cols in feature_types.items() for col in cols],columns=["Type","Feature"])
    st.dataframe(class_df,use_container_width=True,hide_index=True)

st.divider()
st.caption("Car Price Data Mining Project · Reproducible analysis based on the supplied CSV, Excel data dictionary and embedded notebook workflow.")
