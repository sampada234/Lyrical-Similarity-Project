# Lyrical Footprint

**Question:** Can a pretrained Transformer sentence encoder find songs and artists whose lyrics resemble my own original writing, and how much of that "similarity" is real signal versus an artifact of the embedding space?

I embed 293,205 Genius song lyrics (2021-2026, at most 10 songs per artist, 103,621 artists) and three of my own lyric snippets with `all-MiniLM-L6-v2`. I rank songs and artists by cosine similarity, cluster and visualize the embedding space, evaluate it against a TF-IDF baseline, test why certain songs keep winning (hubness), and check how stable the results are when my snippets are edited.

## Everything is free and open source
PyTorch, HuggingFace (`sentence-transformers`, `datasets`), scikit-learn, Plotly. No paid APIs, no API keys, nothing to switch on or off. It runs on a free Kaggle or Colab GPU.

## How to run
Single entry point: **`Sampada_Tumuluri_Final_Project.ipynb`**. Run all cells from top to bottom.

**Kaggle:** create a notebook from the file, then Settings > Accelerator > GPU, and turn **Internet on** (the dataset and model download from HuggingFace). Run All.

**Google Colab:** upload the notebook, Runtime > Change runtime type > T4 GPU, then Runtime > Run all.

**Local:**
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook Sampada_Tumuluri_Final_Project.ipynb
```
A CPU works but encoding ~293k songs takes hours, so use a GPU. With a free GPU the full run takes about 30-40 minutes, and the embedding step dominates. Embeddings are recomputed on every run (they are not saved).

The dataset ([`theelderemo/genius-lyrics-cleaned`](https://huggingface.co/datasets/theelderemo/genius-lyrics-cleaned), ~3.2M rows) downloads automatically on the first run. All paths are relative, and outputs are written to `results/`. Every random step is seeded (`random_state = 42`, `default_rng(42)`).

## What the notebook does
| Section | What | Saved to `results/` |
|---|---|---|
| 1. Data Preprocessing | Keep 2021-2026, drop missing and duplicate rows, drop alternate versions by title (live, remix, demo, acoustic, ...), keep at most 10 random songs per artist, strip `[Verse]`-style tags | |
| 2. Transformer Based Embeddings | MiniLM (384-d, L2-normalized, 256-token limit); cosine similarity of my 3 lyrics to every song; top songs and top artists (artists need >= 3 songs) | `top_songs_lyric{1,2,3}.csv`, `top_artists_lyric{1,2,3}.csv` |
| 3. K-Means Clustering | MiniBatch K-Means (k=8), silhouette score, cluster interpretation (size, genre-tag mix, distinctive TF-IDF words, representative songs) | `cluster_summary.csv` |
| 4. PCA Visualizations | 2-D PCA: static PNG plus interactive HTML per lyric (40k-song background sample + all songs of each lyric's top artists) | `pca_clusters.png`, `pca_lyric{1,2,3}.html` |
| 5. Artist Similarity | Similarity of each lyric to my five most-streamed artists | `favorite_artists.csv` |
| 6. Evaluation | Genre-tag precision@10 for MiniLM vs TF-IDF vs random (same-artist neighbours excluded; 95% CIs; paired difference) | `eval_results.csv` |
| 7. Hubness Analysis | Why do the same songs keep winning? Pseudo-snippet null model, hubness-adjusted z-scores, random-snippet win rates, best 60-word window matching | `hubness_target_songs.csv`, `hubness_win_rates.csv`, `favorite_best_windows.csv` |
| 8. Robustness | Overlap of the top 20 songs under line shuffles, dropped lines, punctuation removal, half-snippets | `robustness.csv` |
| 9. Saved Results | Headline numbers | `metrics.json` |

## Key results
| Method | Genre-tag precision@10 (95% CI) |
|---|---|
| Random (tag frequency) | 0.307 |
| TF-IDF | 0.476 (+/- 0.018) |
| MiniLM | 0.549 (+/- 0.020) |

MiniLM beats TF-IDF by 0.073 +/- 0.020 (paired, 1,000 query songs).

- **Matches depend heavily on shared words.** For lyric 3, 7 of the top 10 raw matches have "toxic" in the title, and the snippet uses that word three times.
- **Some winners are hubs, not real matches.** "Painkillers" (Gracie Abrams) wins 33.6% of random snippets and "Neck of the Woods" (Maisie Peters) wins 40.7%, against 10% by chance. "Painkillers" is at the 99.6th percentile of hubness; after hubness adjustment its rank among 293,205 songs falls from 1,414-6,983 to 26,550-46,362. Taylor Swift's winners win at about chance (9-10%) and Olivia Rodrigo's win 1-14%, so they are better evidence of snippet-specific similarity.
- **Results are only moderately stable.** Shuffling lines keeps 42-52% of the top 20; keeping only the second half keeps 5-25%.
- **Clusters are weakly separated** (cosine silhouette 0.038); cluster 3 is the clearest (91% rap, explicit slang).

Full discussion: `report/Sampada_Tumuluri_Final_Report.pdf`.

## Extra credit
- **Robustness evaluation** of retrieval under five kinds of edits to each lyric (Section 8).
- **Uncertainty estimation:** 95% confidence intervals on precision@10 and a paired MiniLM-minus-TF-IDF confidence interval (Section 6).
- **Null-model analysis** with 2,000 pseudo-snippets to detect hub songs and compute hubness-adjusted scores (Section 7).

## Repo layout
```
Sampada_Tumuluri_Final_Project.ipynb   all code, with outputs
requirements.txt
README.md
results.zip                               tables, figures, metrics.json (written by the notebook)
Sampada_Tumuluri_Final_Report.pdf         final report (PDF)
```

## Limitations
- Genre tag is a coarse proxy for "lyrical similarity"; there is no human-labelled ground truth.
- MiniLM is used frozen (no fine-tuning), is general-purpose, and truncates lyrics at 256 tokens (73% of songs are longer than ~190 words).
- Genius contains non-Spotify releases, alternate versions, non-English songs and some spam pages that title filters do not catch. The title filter also removes any song with "acoustic" in its title.
- Three snippets is a tiny sample, so conclusions about my writing are anecdotal.
- 10 songs per artist is a random subsample, so artist averages are noisy.
