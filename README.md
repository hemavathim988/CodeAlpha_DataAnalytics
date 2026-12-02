# CodeAlpha Data Analytics Internship – Month 1

Three tasks completed (required: 2 or 3). Python 3 · pandas · seaborn · matplotlib · scipy · scikit-learn.

| Task | Folder | Run | Output |
|------|--------|-----|--------|
| 2. Exploratory Data Analysis | `task2_eda/` | `python eda_breast_cancer.py` | 5 charts, `eda_report.txt`, hypothesis-test & outlier CSVs |
| 3. Data Visualization | `task3_data_visualization/` | `python visualize_wine.py` | 6 charts + combined `00_dashboard.png` |
| 4. Sentiment Analysis | `task4_sentiment_analysis/` | `python sentiment_analysis.py [your.csv]` | 6 charts + `sentiment_results.csv` |

Install: `pip install -r requirements.txt`

## Task 2 – EDA (Breast Cancer Wisconsin, 569 rows × 30 features)
Questions asked first: structure, class balance, discriminating features, redundancy, outliers/skew.
- No missing values or duplicates; 63% benign / 37% malignant.
- Welch t-test + Cohen's d: 26 of 30 features differ significantly between groups; strongest are *worst concave points*, *worst perimeter*, *mean concave points*.
- 21 feature pairs have |r| > 0.90 (radius/perimeter/area are near-duplicates) → multicollinearity risk.
- 22 features are strongly skewed (|skew| > 1) and several have many outliers → transform/scale before modelling.

## Task 3 – Data Visualization (Wine, 178 samples × 13 features)
Data story: *what chemical fingerprint separates the three cultivars?* Violin plots, scatter, correlation heatmap, standardised fingerprint heatmap, PCA projection and a one-page dashboard.
- Cultivar 0: highest alcohol and proline. Cultivar 1: lowest colour intensity. Cultivar 2: lowest flavanoids.
- Two principal components capture 55% of variance and already cluster the cultivars.

## Task 4 – Sentiment Analysis
Lexicon-based NLP (negation handling, intensifiers, emotion tags: joy/anger/sadness/frustration/trust). Uses VADER automatically if installed.
- Input: `sample_reviews.csv` – 44 **hand-written sample** reviews (headphones, phone, book, restaurant) with star ratings.
- Result: 22 positive / 5 neutral / 17 negative; 95.5% agreement with star-rating labels.
- Note: the built-in lexicon was tuned while building on this small sample, so the agreement figure is optimistic. For a real evaluation, run it on a real review dataset (e.g. Amazon reviews, tweets, news headlines): `python sentiment_analysis.py reviews.csv` (needs a `review` column; `product` and `rating` optional).

Author: Hemavathi M
