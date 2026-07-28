# Movie Recommendation System — Item-Based Collaborative Filtering (IBCF)

A movie recommender system built from scratch in Python on the MovieLens 1M dataset (1,000,209 ratings from 6,040 users across 3,706 movies). Given a user's rating history, the system predicts ratings for unseen movies and returns a personalized top-10 recommendation list.

*Graduate coursework project for CS 598 — Practical Statistical Learning, University of Illinois at Urbana-Champaign. Completed as a team of 3.*

## Approach

**1. Sparse rating matrix construction.** Ratings are loaded into a SciPy CSR sparse matrix (6,040 × 3,706) and row-centered by subtracting each user's mean rating, so similarity reflects relative preference rather than differences in how generously users rate.

**2. Item-item cosine similarity.** Pairwise cosine similarity is computed between all movie columns of the centered matrix, mapped to [0, 1], and masked to require a minimum of 3 co-raters per movie pair — removing unreliable similarities based on tiny overlaps. Each movie's similarity list is then pruned to its **top-30 nearest neighbors** to keep prediction fast and focused on the strongest signals.

**3. Rating prediction.** For each unrated movie, the predicted rating is a similarity-weighted average of the user's existing ratings over that movie's neighbor set.

**4. Cold-start fallback.** When a user has too few ratings to produce a full top-10 list, the system falls back to a **weighted popularity score** (an IMDb-style Bayesian average) that shrinks each movie's average rating toward the global mean in proportion to its rating count — favoring movies that are both highly and widely rated over obscure titles with a handful of perfect scores.

## Validation

- **Real user test:** an existing user with 542 ratings receives recommendations dominated by highly-rated dramas, consistent with their observed genre preferences.
- **Cold-start test:** a simulated new user who rated only *Star Wars: Episode IV* (5★) and *Independence Day* (4★) receives recognizable, genre-consistent titles (*Toy Story*, *Twelve Monkeys*, *Braveheart*, *Pulp Fiction*), demonstrating sensible behavior from just two data points.

## Tech Stack

Python · pandas · NumPy · SciPy (sparse matrices) · scikit-learn

## Repository Contents

- `PSL_598_Project_3.ipynb` — full notebook: data loading, popularity analysis, similarity computation, IBCF prediction function, and both validation tests.

## Data

[MovieLens 1M dataset](https://grouplens.org/datasets/movielens/1m/) (`movies.dat`, `ratings.dat`, `users.dat`) — not included in this repo; download from GroupLens and place alongside the notebook.

## Team

Abdullah Shah · Edward Chen · Ryley Higa
