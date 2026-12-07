# Lyrical Footprint

**Question:** can a pretrained Transformer sentence encoder find songs and artists whose lyrics resemble my own original writing, and how much of that "similarity" is real signal vs. an artifact of the embedding space?

I embed ~290k Genius song lyrics (2021-2026, max 10 songs per artist) and three of my own lyric snippets with `all-MiniLM-L6-v2`, rank songs/artists by cosine similarity, cluster and visualize the embedding space, then evaluate it (TF-IDF baseline), test why certain songs keep winning (hubness), and check robustness to rewriting my snippets.

## Everything here is free
Open-source only (PyTorch, HuggingFace `sentence-transformers` + `datasets`, scikit-learn, Plotly). No paid APIs, no API keys, nothing to flip. Runs on a free Colab T4.

## Run it (single entry point: `Lyrical_Footprint_Final.ipynb`)
**Google Colab (recommended):**
1. Upload the notebook and open it.
2. Runtime > Change runtime type > **T4 GPU**.
3. Runtime > **Run all**. First run is ~30-40 min (mostly the one-time embedding of ~290k songs); embeddings are cached in `cache/`, so re-runs take a few minutes.

The first run downloads the dataset ([`theelderemo/genius-lyrics-cleaned`](https://huggingface.co/datasets/theelderemo/genius-lyrics-cleaned), ~2.5 GB). All paths are relative; all randomness is seeded (`seed = 42`). Every setting lives in the `CFG` dict in the first code cell.

## What the notebook does
| Section | What | Output |
|---|---|---|
| 1 | Load and filter data (2021-2026, no duplicates/live/remix/demo versions, <= 10 songs per artist, strip `[Verse]` tags) | |
| 2 | MiniLM embeddings (384-d, L2-normalized, 256-token limit), cached | `cache/` |
| 3 | Cosine similarity: top songs, top artists (>= 3 songs), favorite-artist comparison | `top_songs_*.csv`, `top_artists_*.csv`, `favorite_artists.csv` |
| 4 | MiniBatch K-Means (k=8), silhouette, cluster interpretation (tag mix, distinctive words) | `cluster_*.csv` |
| 5 | PCA visualization (interactive + static) | `pca_clusters.png`, `pca_lyric{1,2,3}.html` |
| 6 | Evaluation: genre-tag precision@10 for MiniLM vs TF-IDF vs random (same-artist excluded, 95% CIs) | `eval_results.csv` |
| 7 | Hubness investigation: pseudo-snippet null, hubness-corrected ranking, win-rate test, window-level matching | `hubness_*.csv`, `favorite_best_windows.csv` |
| 8 | Robustness: stability of top-20 under line shuffles, dropped lines, punctuation removal, half-snippets | `robustness.csv` |
| 9 | Save all headline numbers | `metrics.json` |

## Results

| Method | Genre-tag precision@10 |
|---|---|
| Random | 0.307 |
| TF-IDF | 0.476 |
| MiniLM | 0.549 |

Key findings: see Section 11 of the notebook and the final report.

## Repo layout
```
Lyrical_Footprint_Final.ipynb   single entry point (all code)
requirements.txt
README.md
results/                        generated tables, figures, metrics.json
report/                         final report (PDF)
```

## Limitations
- Genre tag is a coarse proxy for "lyrical similarity"; there is no human-labelled ground truth.
- MiniLM is used frozen (no fine-tuning), is general-purpose, and truncates lyrics at 256 tokens.
- Genius includes non-Spotify, alternate-version and non-English songs; some slip through the title filters.
- Three snippets is a tiny sample, so conclusions about my writing are anecdotal.
- 10 songs per artist is a random subsample, so artist averages are noisy.
