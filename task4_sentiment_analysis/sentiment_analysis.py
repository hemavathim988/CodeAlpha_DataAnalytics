"""
Task 4: Sentiment Analysis
Classifies review text as Positive / Negative / Neutral using a lexicon-based NLP approach,
detects basic emotions, and compares predictions with the star ratings.

Run : python sentiment_analysis.py [reviews.csv]
      The CSV needs a text column named `review`; optional `product` and `rating` columns.
      Default input: sample_reviews.csv (44 hand-written sample product/service reviews).
      Replace with real Amazon / social-media / news data to analyse real opinion.

If the `vaderSentiment` package is installed (pip install vaderSentiment) it is used automatically;
otherwise the built-in lexicon scorer below is used (no extra dependencies).
"""
import os
import re
import sys
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
os.makedirs(OUT, exist_ok=True)
sns.set_theme(style="whitegrid")

# ---------------- Lexicons ----------------
POSITIVE = {
    "love": 3, "loved": 3, "amazing": 3, "fantastic": 3, "excellent": 3, "brilliant": 3, "wonderful": 3,
    "best": 3, "perfect": 3, "awesome": 3, "gorgeous": 2.5, "beautiful": 2.5, "impressive": 2.5,
    "inspiring": 2.5, "delicious": 2.5, "happy": 2.5, "great": 2.5, "good": 2, "nice": 1.5, "fine": 0.5,
    "decent": 1, "enjoyable": 2, "friendly": 2, "helpful": 2, "kind": 2, "lovely": 2.5, "fast": 1.5,
    "smooth": 1.5, "comfortable": 2, "clever": 2, "moving": 2, "engaging": 2, "fresh": 1.5,
    "recommend": 2, "recommended": 2, "easy": 1.5, "value": 1, "super": 2, "flavours": 1,
    "tasted": 0.5, "engaging": 2, "okay": 0.3, "acceptable": 0.5, "well": 1,
}
NEGATIVE = {
    "terrible": -3, "awful": -3, "horrible": -3, "worst": -3, "disgusting": -3, "hate": -3, "hated": -3,
    "useless": -2.5, "waste": -2.5, "broke": -2.5, "broken": -2.5, "disappointing": -2.5,
    "disappointed": -2.5, "frustrating": -2.5, "rude": -2.5, "dirty": -2.5, "bad": -2, "poor": -2,
    "weak": -2, "slow": -1.5, "boring": -2, "dull": -2, "buggy": -2, "confusing": -1.5, "cold": -1.5,
    "overpriced": -2, "cracked": -2, "overheats": -2, "freezing": -2, "regret": -2.5, "hurt": -2,
    "predictable": -1.5, "bored": -2, "drains": -2, "stopped": -1.5, "never": -0.5, "small": -0.7,
    "unclear": -1.5, "overheat": -2, "badly": -2, "awful": -3, "impressed": 0,
}
NEGATIONS = {"not", "no", "never", "n't", "hardly", "without", "cannot"}
INTENSIFIERS = {"very": 1.4, "really": 1.3, "absolutely": 1.5, "extremely": 1.5, "so": 1.2,
                "highly": 1.3, "completely": 1.4, "super": 1.3, "totally": 1.3}

EMOTIONS = {
    "joy": {"love", "loved", "happy", "amazing", "wonderful", "fantastic", "enjoyable", "delicious", "lovely",
            "brilliant", "excellent", "best", "great", "inspiring", "impressive"},
    "anger": {"rude", "awful", "terrible", "horrible", "worst", "disgusting", "hate", "hated", "useless"},
    "sadness": {"disappointed", "disappointing", "regret", "waste", "dull", "boring", "bored"},
    "frustration": {"frustrating", "slow", "buggy", "freezing", "overheats", "drains", "confusing", "broke"},
    "trust": {"recommend", "recommended", "reliable", "helpful", "friendly", "kind", "easy", "comfortable"},
}


def tokenize(text):
    text = text.lower().replace("n't", " not")
    return re.findall(r"[a-z']+", text)


def lexicon_score(text):
    """Sum word polarity with negation flipping (window of 3 words) and intensifier scaling."""
    tokens = tokenize(text)
    score, hits = 0.0, []
    for i, tok in enumerate(tokens):
        val = POSITIVE.get(tok, 0) or NEGATIVE.get(tok, 0)
        if not val:
            continue
        if i > 0 and tokens[i - 1] in INTENSIFIERS:
            val *= INTENSIFIERS[tokens[i - 1]]
        if any(t in NEGATIONS for t in tokens[max(0, i - 3):i]):
            val *= -0.8
        score += val
        hits.append(tok)
    norm = score / (abs(score) + 4)            # squash to (-1, 1)
    return norm, hits


try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    _vader = SentimentIntensityAnalyzer()
    METHOD = "VADER"

    def score_text(text):
        return _vader.polarity_scores(text)["compound"], []
except ImportError:
    METHOD = "Built-in lexicon (negation + intensifier aware)"
    score_text = lexicon_score


def label(score, pos=0.2, neg=-0.2):
    return "Positive" if score >= pos else "Negative" if score <= neg else "Neutral"


def star_label(r):
    return "Positive" if r >= 4 else "Negative" if r <= 2 else "Neutral"


def detect_emotions(text):
    toks = set(tokenize(text))
    return [e for e, words in EMOTIONS.items() if toks & words]


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "sample_reviews.csv")
    df = pd.read_csv(path)
    results = df["review"].apply(score_text)
    df["score"] = [r[0] for r in results]
    df["keywords"] = [", ".join(r[1]) for r in results]
    df["sentiment"] = df["score"].apply(label)
    df["emotions"] = df["review"].apply(lambda t: ", ".join(detect_emotions(t)))
    df.to_csv(os.path.join(OUT, "sentiment_results.csv"), index=False)

    print(f"Method: {METHOD}\nReviews analysed: {len(df)}\n")
    dist = df["sentiment"].value_counts()
    print("Sentiment distribution:\n", dist.to_string(), "\n")

    palette = {"Positive": "#2ecc71", "Neutral": "#95a5a6", "Negative": "#e74c3c"}

    # 1. overall distribution
    plt.figure(figsize=(5.5, 4))
    order = [s for s in ["Positive", "Neutral", "Negative"] if s in dist.index]
    ax = sns.countplot(data=df, x="sentiment", order=order, hue="sentiment", palette=palette, legend=False)
    for p in ax.patches:
        ax.annotate(int(p.get_height()), (p.get_x() + p.get_width() / 2, p.get_height()), ha="center", va="bottom")
    plt.title("Overall sentiment"); plt.xlabel("")
    plt.tight_layout(); plt.savefig(f"{OUT}/01_sentiment_distribution.png", dpi=150); plt.close()

    # 2. per product
    if "product" in df:
        prod = df.groupby("product")["score"].mean().sort_values()
        print("Average sentiment score by product:\n", prod.round(3).to_string(), "\n")
        plt.figure(figsize=(6.5, 4))
        plt.barh(prod.index, prod.values, color=["#e74c3c" if v < 0 else "#2ecc71" for v in prod.values])
        plt.axvline(0, color="black", lw=0.8)
        plt.title("Average sentiment score by product"); plt.xlabel("Mean compound score (-1 to +1)")
        plt.tight_layout(); plt.savefig(f"{OUT}/02_sentiment_by_product.png", dpi=150); plt.close()

        ct = pd.crosstab(df["product"], df["sentiment"], normalize="index") * 100
        ct = ct.reindex(columns=[c for c in ["Positive", "Neutral", "Negative"] if c in ct.columns])
        ct.plot(kind="bar", stacked=True, figsize=(7, 4.2), color=[palette[c] for c in ct.columns])
        plt.ylabel("% of reviews"); plt.xlabel(""); plt.xticks(rotation=0)
        plt.title("Sentiment mix per product"); plt.legend(title="")
        plt.tight_layout(); plt.savefig(f"{OUT}/03_sentiment_mix_by_product.png", dpi=150); plt.close()

    # 3. top words
    stop = {"the", "a", "an", "and", "is", "was", "it", "i", "to", "of", "for", "this", "that", "are", "have", "my"}
    pos_words = Counter(w for t in df[df.sentiment == "Positive"]["review"] for w in tokenize(t) if w not in stop)
    neg_words = Counter(w for t in df[df.sentiment == "Negative"]["review"] for w in tokenize(t) if w not in stop)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, cnt, title, col in [(axes[0], pos_words, "Top words in positive reviews", "#2ecc71"),
                                (axes[1], neg_words, "Top words in negative reviews", "#e74c3c")]:
        top = cnt.most_common(10)[::-1]
        ax.barh([w for w, _ in top], [c for _, c in top], color=col); ax.set_title(title)
    plt.tight_layout(); plt.savefig(f"{OUT}/04_top_words.png", dpi=150); plt.close()

    # 4. emotions
    emo = Counter(e for cell in df["emotions"] for e in cell.split(", ") if e)
    if emo:
        print("Emotion mentions:", dict(emo.most_common()), "\n")
        plt.figure(figsize=(6.5, 4))
        e_sorted = emo.most_common()
        sns.barplot(x=[c for _, c in e_sorted], y=[e.title() for e, _ in e_sorted], color="#8e44ad")
        plt.title("Emotions detected in reviews"); plt.xlabel("Number of reviews")
        plt.tight_layout(); plt.savefig(f"{OUT}/05_emotions.png", dpi=150); plt.close()

    # 5. validation vs star rating
    if "rating" in df:
        df["star_label"] = df["rating"].apply(star_label)
        acc = (df["sentiment"] == df["star_label"]).mean()
        print(f"Agreement with star-rating labels (4-5 Pos, 3 Neutral, 1-2 Neg): {acc:.1%}")
        cm = pd.crosstab(df["star_label"], df["sentiment"]).reindex(
            index=["Positive", "Neutral", "Negative"], columns=["Positive", "Neutral", "Negative"], fill_value=0)
        print("\nConfusion matrix (rows = star-rating label, columns = predicted):\n", cm.to_string())
        plt.figure(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
        plt.title(f"Predicted vs star-rating sentiment (agreement {acc:.0%})")
        plt.ylabel("Star-rating label"); plt.xlabel("Predicted")
        plt.tight_layout(); plt.savefig(f"{OUT}/06_confusion_matrix.png", dpi=150); plt.close()

        corr = df["rating"].corr(df["score"])
        print(f"\nCorrelation between star rating and sentiment score: {corr:.2f}")

    print("\nMost negative reviews:")
    for _, r in df.nsmallest(3, "score").iterrows():
        print(f"  [{r['score']:+.2f}] {r['review']}")
    print("Most positive reviews:")
    for _, r in df.nlargest(3, "score").iterrows():
        print(f"  [{r['score']:+.2f}] {r['review']}")


if __name__ == "__main__":
    main()
