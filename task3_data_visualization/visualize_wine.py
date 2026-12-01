"""
Task 3: Data Visualization
Dataset : Wine recognition dataset - bundled with scikit-learn (178 samples, 13 chemical features, 3 cultivars)
Run     : python visualize_wine.py       (charts saved to ./outputs)

Data story: "What chemical fingerprint separates the three wine cultivars?"
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(OUT, exist_ok=True)
sns.set_theme(style="whitegrid", font_scale=1.0)
PALETTE = {"Cultivar 0": "#8e44ad", "Cultivar 1": "#e67e22", "Cultivar 2": "#16a085"}


def load_data():
    raw = load_wine(as_frame=True)
    df = raw.frame.copy()
    df["cultivar"] = df["target"].map(lambda x: f"Cultivar {x}")
    return df.drop(columns="target"), list(raw.feature_names)


def save(name):
    plt.tight_layout()
    plt.savefig(f"{OUT}/{name}", dpi=150, bbox_inches="tight")
    plt.close()


def main():
    df, feats = load_data()

    # 1. Class distribution (donut)
    counts = df.cultivar.value_counts().sort_index()
    plt.figure(figsize=(5, 5))
    plt.pie(counts, labels=counts.index, autopct="%1.0f%%", startangle=90,
            colors=[PALETTE[c] for c in counts.index], wedgeprops=dict(width=0.45, edgecolor="white"))
    plt.title("Share of samples per cultivar")
    save("01_cultivar_share.png")

    # 2. Distribution comparison: violins for 4 key features
    key = ["alcohol", "flavanoids", "color_intensity", "proline"]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5))
    for ax, f in zip(axes, key):
        sns.violinplot(data=df, x="cultivar", y=f, hue="cultivar", palette=PALETTE,
                       inner="quartile", ax=ax, legend=False)
        ax.set_title(f.replace("_", " ").title()); ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=20)
    fig.suptitle("Four features that separate the cultivars", fontsize=14, y=1.03)
    save("02_violin_key_features.png")

    # 3. Relationship: scatter with regression-free colour grouping
    plt.figure(figsize=(7, 5.5))
    sns.scatterplot(data=df, x="flavanoids", y="proline", hue="cultivar", palette=PALETTE,
                    s=70, alpha=0.85, edgecolor="white")
    plt.title("Flavanoids vs Proline: clear cluster separation")
    save("03_scatter_flavanoids_proline.png")

    # 4. Correlation heatmap
    plt.figure(figsize=(11, 9))
    corr = df[feats].corr()
    sns.heatmap(corr, cmap="vlag", center=0, annot=True, fmt=".1f", annot_kws={"size": 7},
                square=True, cbar_kws={"shrink": .7})
    plt.title("Correlation between chemical properties")
    save("04_correlation_heatmap.png")

    # 5. Mean feature profile per cultivar (standardised) - heatmap
    scaled = df.copy()
    scaled[feats] = StandardScaler().fit_transform(df[feats])
    profile = scaled.groupby("cultivar")[feats].mean()
    plt.figure(figsize=(12, 3.8))
    sns.heatmap(profile, cmap="PiYG", center=0, annot=True, fmt=".1f", annot_kws={"size": 8},
                cbar_kws={"label": "z-score"})
    plt.title("Chemical fingerprint of each cultivar (standardised means)")
    plt.xticks(rotation=35, ha="right")
    save("05_cultivar_fingerprint.png")

    # 6. PCA projection
    pcs = PCA(n_components=2).fit(scaled[feats])
    proj = pcs.transform(scaled[feats])
    var = pcs.explained_variance_ratio_
    plt.figure(figsize=(7, 5.5))
    for c, col in PALETTE.items():
        m = df.cultivar == c
        plt.scatter(proj[m, 0], proj[m, 1], c=col, label=c, s=60, alpha=0.85, edgecolor="white")
    plt.xlabel(f"PC1 ({var[0]:.0%} of variance)"); plt.ylabel(f"PC2 ({var[1]:.0%} of variance)")
    plt.title("PCA: 13 features compressed to 2 dimensions")
    plt.legend()
    save("06_pca_projection.png")

    # 7. Combined dashboard
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 3)
    ax = fig.add_subplot(gs[0, 0])
    ax.pie(counts, labels=counts.index, autopct="%1.0f%%", startangle=90,
           colors=[PALETTE[c] for c in counts.index], wedgeprops=dict(width=0.45, edgecolor="white"))
    ax.set_title("Samples per cultivar")
    ax = fig.add_subplot(gs[0, 1])
    sns.boxplot(data=df, x="cultivar", y="alcohol", hue="cultivar", palette=PALETTE, ax=ax, legend=False)
    ax.set_title("Alcohol content"); ax.set_xlabel("")
    ax = fig.add_subplot(gs[0, 2])
    sns.boxplot(data=df, x="cultivar", y="color_intensity", hue="cultivar", palette=PALETTE, ax=ax, legend=False)
    ax.set_title("Colour intensity"); ax.set_xlabel("")
    ax = fig.add_subplot(gs[1, 0])
    sns.scatterplot(data=df, x="flavanoids", y="proline", hue="cultivar", palette=PALETTE, s=50, ax=ax, legend=False)
    ax.set_title("Flavanoids vs Proline")
    ax = fig.add_subplot(gs[1, 1])
    for c, col in PALETTE.items():
        m = df.cultivar == c
        ax.scatter(proj[m, 0], proj[m, 1], c=col, label=c, s=45, alpha=0.85, edgecolor="white")
    ax.set_title("PCA projection"); ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.legend(fontsize=8)
    ax = fig.add_subplot(gs[1, 2])
    top_corr = corr["flavanoids"].drop("flavanoids").sort_values()
    ax.barh(top_corr.index, top_corr.values, color=["#c0392b" if v < 0 else "#2980b9" for v in top_corr.values])
    ax.set_title("Correlation with flavanoids")
    fig.suptitle("Wine Cultivar Analysis Dashboard", fontsize=18, fontweight="bold")
    save("00_dashboard.png")

    print("Saved charts:", sorted(os.listdir(OUT)))
    print("\nINSIGHTS")
    print("* Flavanoids and proline together separate the three cultivars well (proline isolates Cultivar 0, flavanoids isolates Cultivar 2).")
    print("* Cultivar 0 is high in alcohol & proline; Cultivar 1 is low in colour intensity; Cultivar 2 has the lowest flavanoids.")
    print(f"* The first two principal components capture {var.sum():.0%} of total variance and already cluster the cultivars.")


if __name__ == "__main__":
    main()
