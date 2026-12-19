# Data Mining Algorithms

Compact implementations of classic data-mining algorithms (MinHash, isolation forest, reservoir sampling, Flajolet-Martin counting and movie recommenders), each tested and checked against an exact answer or a reference where one exists.

![MinHash estimates against exact Jaccard similarity for 5, 20 and 100 permutations](assets/minhash_accuracy.png)

*MinHash signatures estimate the similarity of two messages. More permutations, less noise.*

## Overview

Many questions about data are simple to state and expensive to answer exactly. Which messages are copies of each other? Which patients look unusual? How many different words went past in a stream? Comparing everything with everything, or storing everything, stops working as the data grow.

This repository covers six such problems. The algorithms live in a small package, `dmalgos`, and each notebook applies one topic to a dataset and looks at where the method fails as well as where it works.

| Topic | Method | Module | Notebook |
|---|---|---|---|
| Near-duplicate messages | Word shingles, MinHash signatures | `near_duplicates.py` | [01](notebooks/01_near_duplicates.ipynb) |
| Products bought together | Association rules (Apriori from the `apyori` library) | `association.py` | [02](notebooks/02_association_rules.ipynb) |
| Movie recommendations | TF-IDF on genres; item-based collaborative filtering | `recommenders.py` | [03](notebooks/03_recommenders.ipynb) |
| Abnormal thyroid records | Isolation forest | `isolation_forest.py` | [04](notebooks/04_isolation_forest.ipynb) |
| Frequent and distinct words in a stream | Reservoir sampling, Flajolet-Martin | `streams.py` | [05](notebooks/05_data_streams.ipynb) |
| Mobile-phone contracts | Imputation and feature engineering | `preparation.py` | [06](notebooks/06_data_preparation.ipynb) |

## Approach

- **MinHash.** Each message becomes a set of word 3-grams. For every random permutation of the vocabulary, the signature keeps the first 3-gram of the message in that order. Two messages agree in a position with probability equal to their Jaccard similarity.
- **Isolation forest.** Trees split the data with random cuts until leaves hold at most 100 points. Outliers are isolated early, so a small average depth means a high score. Every tree uses all the data, without the subsampling of the original paper.
- **Item-based recommender.** Movies are similar when the same people rate them alike (Pearson correlation). A pair needs at least 100 common ratings, otherwise movies with a handful of ratings fill the top of the list.
- **Stream algorithms.** A reservoir keeps a uniform sample of fixed size. Flajolet-Martin keeps one small integer per hash function, and the median of the estimates is reported because the mean is dominated by outliers.

## Results

**Near-duplicates.** 10,000 short messages in Catalan, pairs with a Jaccard similarity of at least 0.5. Exact search finds 68,174 pairs ([`results/near_duplicates.json`](results/near_duplicates.json)).

| Permutations | Precision | Recall |
|---:|---:|---:|
| 5 | 0.990 | 0.985 |
| 20 | 0.991 | 0.996 |
| 100 | 0.998 | 0.998 |

Most duplicates in this collection are literal reposts, which makes the task easy. On a synthetic corpus with many borderline pairs, 5 permutations reach a precision of only 0.32, and 100 reach 0.91.

**Anomaly detection.** 7,200 thyroid records, 7.4% abnormal, mean and standard deviation over ten seeds. Labels are used only for evaluation.

| Model (30 trees) | ROC AUC | Average precision |
|---|---:|---:|
| This implementation | 0.809 ± 0.010 | 0.277 ± 0.022 |
| scikit-learn | 0.812 ± 0.023 | 0.294 ± 0.036 |

![Distribution of outlier scores for normal and abnormal records](assets/isolation_scores.png)

The scores rank patients usefully but do not separate them: reaching 80% recall means a precision of about 16%.

**Streams.** In a stream of one million words, a reservoir of 2,000 words estimates the count of the most frequent word with a relative standard deviation of 9.8%. For 14,983 distinct words, the median of 20 Flajolet-Martin estimates lies between 8,192 and 32,768 in three independent groups, while the mean is off by a factor of 5 to 11.

![Estimated count of the most frequent word for growing reservoir sizes](assets/reservoir_error.png)

**Recommenders.** On 472,971 ratings by 12,676 users, the item-based model is asked for movies for someone who gave 5 stars to *Spider-Man*, *X-Men* and *Hulk*. Requiring 100 common ratings changes the answer completely:

| Rank | No minimum (number of ratings) | At least 100 common ratings (number of ratings) |
|---:|---|---|
| 1 | Infernal Affairs III (6) | Spider-Man 2 (2,268) |
| 2 | In the Realms of the Unreal (14) | X2: X-Men United (2,146) |
| 3 | Upswing (4) | Daredevil (764) |

The content-based model has a different weakness: genres are so coarse that a movie has a median of 277 others with exactly the same similarity.

**Association rules.** In 5,000 baskets of cleaning products, recycled toilet paper and recycled kitchen paper are bought together 2.5 times more often than chance. The notebook also shows rules with a lift of 1,250 that rest on three baskets.

### Limitations

- `similar_pairs` still compares all pairs of signatures. Locality-sensitive hashing would be the next step for larger collections.
- The recommenders are compared only by inspecting their output; there is no held-out evaluation.
- Genre similarity produces many ties, so the order of content-based recommendations is partly arbitrary.

## Repository structure

```
dmalgos/      package with the algorithms
notebooks/    one notebook per topic, with outputs
scripts/      benchmark of MinHash against exact search (writes aggregates only)
results/      output of the benchmark
tests/        unit tests on synthetic data
assets/       figures used in this README
```

## Getting started

```bash
pip install -r requirements.txt
pytest
```

The tests and notebook 01 need no data. For the other notebooks, place the files in `data/`, or point the environment variable `DMALGOS_DATA` to a folder with this layout:

| Path | Source |
|---|---|
| `annthyroid.csv` | [ODDS, annthyroid](http://odds.cs.stonybrook.edu/annthyroid-dataset/) |
| `instacart/instacart-products.csv`, `instacart/instacart-transactions.csv.gz` | [Instacart Market Basket Analysis](https://www.kaggle.com/c/instacart-market-basket-analysis), one basket of product ids per line |
| `movielens-25M-filtered/movies-2000s.csv`, `ratings-2000s.csv` | [MovieLens 25M](https://grouplens.org/datasets/movielens/25m/), movies from 2000 on and 10% of the users |
| `movie_dialog_corpus/movie_lines.tsv.gz` | [Cornell Movie-Dialogs Corpus](https://www.kaggle.com/datasets/Cornell-University/movie-dialog-corpus) |
| `device_db.csv` | Mobile purchase data |

Files prepared in exactly this format are available in the [`practicum/data`](https://github.com/chatox/data-mining-course/tree/master/practicum/data) folder of the repository credited below. The messages of the near-duplicate benchmark come from the [CrisisNLP COVID-19 collection](https://crisisnlp.qcri.org/covid19). They are personal data, so no text or identifier is included here.

## Tech stack

Python, NumPy, pandas, SciPy, scikit-learn, apyori, Matplotlib, pytest, Jupyter.

## Acknowledgements

Some scaffolding derives, with modifications, from [chatox/data-mining-course](https://github.com/chatox/data-mining-course) by Carlos Castillo ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).

## References

- A. Broder. *On the resemblance and containment of documents.* Compression and Complexity of Sequences, 1997.
- R. Agrawal, R. Srikant. *Fast algorithms for mining association rules.* VLDB, 1994.
- F. T. Liu, K. M. Ting, Z.-H. Zhou. *Isolation Forest.* ICDM, 2008.
- J. S. Vitter. *Random sampling with a reservoir.* ACM Transactions on Mathematical Software, 1985.
- P. Flajolet, G. N. Martin. *Probabilistic counting algorithms for data base applications.* Journal of Computer and System Sciences, 1985.
- F. M. Harper, J. A. Konstan. *The MovieLens Datasets: History and Context.* ACM Transactions on Interactive Intelligent Systems, 2015.
- C. Danescu-Niculescu-Mizil, L. Lee. *Chameleons in imagined conversations.* Workshop on Cognitive Modeling and Computational Linguistics, 2011.
