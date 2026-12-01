"""
Task 2: Exploratory Data Analysis (EDA)
Dataset : Breast Cancer Wisconsin (Diagnostic) - bundled with scikit-learn (569 rows, 30 features)
Run     : python eda_breast_cancer.py       (outputs saved to ./outputs)

Swap `load_data()` for pd.read_csv("your_file.csv") to analyse any other dataset.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.datasets import load_breast_cancer

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(OUT, exist_ok=True)
sns.set_theme(style="whitegrid")

QUESTIONS = [
    "1. What is the structure of the data (rows, columns, types, missing values)?",
    "2. Is the diagnosis column balanced between malignant and benign cases?",
    "3. Which features differ most between malignant and benign tumours?",
    "4. Are features highly correlated with each other (redundancy)?",
    "5. Are there outliers or skewed distributions that need treatment before modelling?",
]


def load_data():
    raw = load_breast_cancer(as_frame=True)
    df = raw.frame.copy()
    df["diagnosis"] = df["target"].map({0: "Malignant", 1: "Benign"})
    return df.drop(columns="target")


def main():
    df = load_data()
    features = [c for c in df.columns if c != "diagnosis"]
    lines = []
    log = lines.append

    log("EXPLORATORY DATA ANALYSIS - Breast Cancer Wisconsin (Diagnostic)\n")
    log("QUESTIONS ASKED BEFORE ANALYSIS")
    lines.extend(QUESTIONS)

    # ---- Q1: structure ----
    log("\n--- Q1: DATA STRUCTURE ---")
    log(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    log(f"Numeric features: {len(features)} | Categorical: 1 (diagnosis)")
    log(f"Missing values: {int(df.isna().sum().sum())}")
    log(f"Duplicate rows: {int(df.duplicated().sum())}")
    log("\nDescriptive statistics (first 8 features):")
    log(df[features[:8]].describe().round(2).T.to_string())

    # ---- Q2: class balance ----
    log("\n--- Q2: CLASS BALANCE ---")
    counts = df["diagnosis"].value_counts()
    for k, v in counts.items():
        log(f"{k}: {v} ({v / len(df):.1%})")
    plt.figure(figsize=(5, 4))
    ax = sns.countplot(data=df, x="diagnosis", hue="diagnosis",
                       palette={"Malignant": "#d9534f", "Benign": "#5cb85c"}, legend=False)
    for p in ax.patches:
        ax.annotate(int(p.get_height()), (p.get_x() + p.get_width() / 2, p.get_height()),
                    ha="center", va="bottom")
    plt.title("Diagnosis distribution")
    plt.tight_layout(); plt.savefig(f"{OUT}/01_class_balance.png", dpi=150); plt.close()

    # ---- Q3: hypothesis tests ----
    log("\n--- Q3: MALIGNANT vs BENIGN (Welch t-test + Cohen's d) ---")
    mal, ben = df[df.diagnosis == "Malignant"], df[df.diagnosis == "Benign"]
    rows = []
    for f in features:
        t, p = stats.ttest_ind(mal[f], ben[f], equal_var=False)
        pooled = np.sqrt((mal[f].var() + ben[f].var()) / 2)
        d = (mal[f].mean() - ben[f].mean()) / pooled
        rows.append((f, mal[f].mean(), ben[f].mean(), d, p))
    tests = pd.DataFrame(rows, columns=["feature", "mean_malignant", "mean_benign", "cohens_d", "p_value"])
    tests["abs_d"] = tests.cohens_d.abs()
    tests = tests.sort_values("abs_d", ascending=False)
    tests.drop(columns="abs_d").round(4).to_csv(f"{OUT}/hypothesis_tests.csv", index=False)
    sig = (tests.p_value < 0.05).sum()
    log(f"H0: feature means are equal across groups. Significant at p<0.05: {sig}/{len(features)} features.")
    log("Top 8 most discriminating features (largest |Cohen's d|):")
    log(tests.head(8).drop(columns="abs_d").round(3).to_string(index=False))
    top6 = tests.head(6).feature.tolist()

    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, f in zip(axes.ravel(), top6):
        sns.boxplot(data=df, x="diagnosis", y=f, hue="diagnosis", ax=ax,
                    palette={"Malignant": "#d9534f", "Benign": "#5cb85c"}, legend=False)
        ax.set_title(f)
    fig.suptitle("Top 6 discriminating features by diagnosis", fontsize=14)
    plt.tight_layout(); plt.savefig(f"{OUT}/02_top_features_boxplots.png", dpi=150); plt.close()

    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, f in zip(axes.ravel(), top6):
        sns.histplot(data=df, x=f, hue="diagnosis", kde=True, ax=ax, stat="density",
                     common_norm=False, palette={"Malignant": "#d9534f", "Benign": "#5cb85c"})
        ax.set_title(f)
    plt.tight_layout(); plt.savefig(f"{OUT}/03_top_features_distributions.png", dpi=150); plt.close()

    # ---- Q4: correlation ----
    log("\n--- Q4: CORRELATION / REDUNDANCY ---")
    corr = df[features].corr()
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr, cmap="coolwarm", center=0, square=True, cbar_kws={"shrink": .7})
    plt.title("Feature correlation matrix")
    plt.tight_layout(); plt.savefig(f"{OUT}/04_correlation_heatmap.png", dpi=150); plt.close()
    pairs = (corr.where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack()
             .rename("r").reset_index())
    pairs.columns = ["feature_1", "feature_2", "r"]
    high = pairs[pairs.r.abs() > 0.9].sort_values("r", ascending=False)
    log(f"Feature pairs with |r| > 0.90: {len(high)}")
    log(high.head(8).round(3).to_string(index=False))
    log("Insight: radius, perimeter and area (mean/worst) are near-duplicates -> multicollinearity risk.")

    # ---- Q5: outliers & skew ----
    log("\n--- Q5: OUTLIERS (IQR rule) & SKEWNESS ---")
    out_rows = []
    for f in features:
        q1, q3 = df[f].quantile([.25, .75]); iqr = q3 - q1
        n = int(((df[f] < q1 - 1.5 * iqr) | (df[f] > q3 + 1.5 * iqr)).sum())
        out_rows.append((f, n, df[f].skew()))
    out_df = pd.DataFrame(out_rows, columns=["feature", "n_outliers", "skewness"]).sort_values("n_outliers", ascending=False)
    out_df.round(3).to_csv(f"{OUT}/outliers_skewness.csv", index=False)
    log("Features with most outliers:")
    log(out_df.head(6).round(3).to_string(index=False))
    skewed = (out_df.skewness.abs() > 1).sum()
    log(f"Highly skewed features (|skew| > 1): {skewed}/{len(features)} -> consider log transform / scaling.")
    plt.figure(figsize=(10, 4))
    top_out = out_df.head(10)
    sns.barplot(data=top_out, x="n_outliers", y="feature", color="#4c72b0")
    plt.title("Top 10 features by number of IQR outliers")
    plt.tight_layout(); plt.savefig(f"{OUT}/05_outliers.png", dpi=150); plt.close()

    # ---- Conclusions ----
    log("\n--- KEY TAKEAWAYS ---")
    log(f"* Clean dataset: no missing values or duplicates; mild imbalance ({counts.iloc[0] / len(df):.0%} {counts.index[0]}).")
    log(f"* {sig} of {len(features)} features differ significantly between groups; strongest: {', '.join(top6[:3])}.")
    log(f"* {len(high)} highly correlated pairs -> use feature selection / regularisation before modelling.")
    log(f"* {skewed} features are strongly right-skewed and many have outliers -> scale or transform.")

    report = "\n".join(lines)
    with open(f"{OUT}/eda_report.txt", "w", encoding="utf-8") as f:
        f.write(report)
    print(report)


if __name__ == "__main__":
    main()
