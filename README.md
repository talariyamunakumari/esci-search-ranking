# E-commerce Product Search Ranking (Amazon ESCI)

A learning-to-rank pipeline that ranks products for shopping queries using the Amazon Shopping Queries (ESCI) dataset. The project compares lexical baselines (BM25, TF-IDF), sentence-embedding similarity and a LightGBM LambdaRank model, and analyzes where the ranker fails.

## Results

Evaluated on 2,000 held-out test queries (US locale, reduced ESCI set).

| Model | NDCG@10 | MRR |
|---|---|---|
| BM25 | 0.7600 | 0.9311 |
| TF-IDF | 0.7682 | 0.9394 |
| Embedding similarity (MiniLM) | 0.7914 | 0.9515 |
| **LightGBM LambdaRank** | **0.7966** | **0.9542** |

- LightGBM improves NDCG@10 by **4.8%** over BM25 and **0.7%** over embedding similarity alone.
- Most of the lift over the lexical baselines comes from sentence embeddings. Per-query relative features and early stopping on a validation split add a smaller, consistent gain on top.

## Problem

Given a search query and a list of candidate products, rank the products so the most relevant appear first. ESCI labels each query-product pair as:

| Label | Meaning | Gain used |
|---|---|---|
| E | Exact | 3 |
| S | Substitute | 2 |
| C | Complement | 1 |
| I | Irrelevant | 0 |

## Dataset

Amazon Shopping Queries Dataset (ESCI), reduced version (Task 1), US locale only.
Source: https://github.com/amazon-science/esci-data

The data is not included in this repo. Download these two files and place them in `data/esci-data/shopping_queries_dataset/`:

- `shopping_queries_dataset_examples.parquet`
- `shopping_queries_dataset_products.parquet`

Experiments use a sample of **5,000 train queries and 2,000 test queries** so the full pipeline runs on a laptop.


## Project structure

```
esci-search-ranking/
├── notebooks/
│   ├── load_data.ipynb        # load, filter and merge ESCI files
│   ├── explore_data.ipynb     # label distribution, gain mapping
│   ├── baselines.ipynb        # BM25 and TF-IDF baselines
│   ├── features.ipynb         # feature engineering and embeddings
│   ├── ranker.ipynb           # first LightGBM version
│   └── final_ranker.ipynb     # per-query features, validation split, final results
├── src/
│   └── metrics.py             # NDCG@10 and MRR helpers
├── results/
│   ├── final_results.csv
│   └── feature_importance.png
├── requirements.txt
└── README.md
```

## How to reproduce

```bash
# 1. Create and activate an environment
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # Mac/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download the ESCI files into data/esci-data/shopping_queries_dataset/

# 4. Run the notebooks in this order:
#    load_data -> explore_data -> baselines -> features -> final_ranker
```

## Tech stack

Python, Pandas, NumPy, Scikit-learn, rank_bm25, sentence-transformers (`all-MiniLM-L6-v2`), LightGBM, Matplotlib

## Approach

1. **Data exploration:** label distribution, query length, missing fields, label-to-gain mapping.
2. **Baselines:** BM25 (fitted per query on its candidates) and TF-IDF cosine similarity.
3. **Features (24 total):**
   - Lexical: BM25, TF-IDF cosine, title token overlap, brand match, color match
   - Metadata: query length, title length, description length, has-description, has-brand
   - Semantic: cosine similarity from `all-MiniLM-L6-v2` sentence embeddings (query vs product title)
   - Per-query relative features: rank, z-score and gap-to-best for each score, plus candidate count
4. **Ranker:** LightGBM `LGBMRanker` with the LambdaRank objective, trained with one group per query.
5. **Validation:** 15% of train queries held out for early stopping, so the test set is never used for model selection.
6. **Evaluation:** NDCG@10 and MRR on test queries, feature importance and failure analysis.

## Evaluation notes

- NDCG@10 uses gains E=3, S=2, C=1, I=0.
- MRR counts any product with gain above 0 (Exact, Substitute or Complement) as relevant. Most candidates are relevant, so MRR saturates quickly and NDCG@10 is the more informative metric.
- Train and test use different queries (query-grouped split), so no query appears in both.
- Queries whose candidates are all labeled Irrelevant score 0 for every model, which lowers the absolute NDCG values. They are kept in the averages for all models alike.
- With a 2,000-query test sample, differences below about 1% should be treated as small.

## Key findings

- LightGBM LambdaRank achieved the best NDCG@10 (0.7966), a 4.8% improvement over BM25 (0.7600) and 0.7% over embedding similarity alone (0.7914).
- Sentence embeddings gave the largest single jump over the lexical baselines. Per-query relative features and early stopping added a smaller gain.
- Feature importance (gain) shows that relative embedding features dominate: `emb_sim_z`, `emb_sim_gap` and `emb_sim_rank` are the top three, ahead of the raw similarity score. Comparing a product with the other candidates for the same query was more useful to the ranker than the raw scores. BM25 and brand/color flags contributed little.

![Feature importance](results/feature_importance.png)

## Failure analysis

I inspected the lowest-scoring test queries. Several scored NDCG@10 = 0 because every candidate was labeled Irrelevant, so no ranking could help. These reflect label noise or weak candidate sets rather than model error.

Among the genuine model failures, these patterns appeared:

1. **Negation is ignored.** Queries such as "thread for beads without wax" and "hottest models without cloth" return products containing the excluded term.
2. **Model numbers and part codes.** Queries like "jms580" and "yaqin 300b" are not understood by general-purpose sentence embeddings, so ranking falls back on brand overlap.
3. **Numeric constraints.** "TV stand for TVs up to 90" is not checked against product size specifications.
4. **Non-English and conversational queries** (for example a Spanish query for belts, or "no it's not his bike") performed poorly.

At rank 1, LightGBM returned an Exact match for 66.6% of test queries, a Substitute for 21.8%, a Complement for 4.0% and an Irrelevant product for 7.6%. Substitutes are the most common non-Exact top result, and some of the Irrelevant top-1 results come from queries where no candidate was relevant.

## Limitations and next steps

- Results come from a sample of queries, not the full dataset.
- Only product titles are embedded. Descriptions, bullet points and brand fields are not used by the embedding model.
- A general-purpose embedding model was used without fine-tuning.
- Possible improvements:
  - negation-aware features
  - an exact-match boost for model numbers and part codes
  - structured attribute extraction for sizes and quantities
  - a fine-tuned cross-encoder reranker