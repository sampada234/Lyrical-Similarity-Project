# Lyrical-Similarity-Project

## Lyrical Similarity

Which songs and artists sound like my own lyrics? This project embeds ~20k Genius song lyrics (2021-2026) and three of my original lyric snippets with a pretrained Transformer (all-MiniLM-L6-v2), then ranks songs/artists by cosine similarity, clusters the embedding space, visualizes it with PCA, and evaluates the embeddings against a TF-IDF baseline.

## Everything is free
- Open-source only (PyTorch, HuggingFace sentence-transformers / datasets, scikit-learn, Plotly).
- No paid APIs, no API keys. Runs in about 30ish minutes in the Collab free GPU
- Dataset: theelderemo/genius-lyrics-cleaned, downloaded automatically (~2.5 GB, first run only)

## Pipeline
1) Preprocess: keep songs 2021-2026, drop missing/duplicate rows and remix/live/demo/etc. titles, strip heading annotations and whitespace. Sample --n-artists random artists (the 5 favorites are always included), max 10 songs each.
2) Embed: MiniLM, 384-d, L2-normalized, max_seq_length=256 tokens (longer lyrics are truncated)
3) Retrieve: cosine similarity of each of my lyrics to every song; top-10 songs and top-10 artists (avg similarity, min 3 songs). Comparison against five favorite artists.
4) Cluster: MiniBatchKMeans (k=8); my lyrics assigned to clusters with representative songs per cluster.
5) Visualize: PCA to 2-D interative clustering model
6) Evaluate: genre-tag precision@10 (same-artist neighbours excluded) for MiniLM vs. TF-IDF vs. random; k-means silhouette; MiniLM-vs-TF-IDF top-artist Jaccard overlap.
