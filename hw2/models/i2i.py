import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

PPR_FEATURES = ["ppr_score", "title_cosine", "candidate_likes_log", "graph_weight_log"]


def build_catalog_pairs(catalog, titles, likes, graph, candidates, ppr_scores):
    items = np.asarray(catalog)
    candidates = candidates.copy()
    title_vectors = TfidfVectorizer(ngram_range=(1, 2), max_features=80_000,
                                    dtype=np.float32).fit_transform(titles)
    popularity = np.asarray(likes.sum(axis=0)).ravel()
    popular = np.lexsort((items, -popularity))[:candidates.shape[1] + 1]
    source = np.zeros(len(items), dtype=np.int8)
    missing = np.flatnonzero(candidates[:, 0] == -1)
    for first in range(0, len(missing), 64):
        anchors = missing[first:first + 64]
        similarity = (title_vectors[anchors] @ title_vectors.T).tocsr()
        for i, anchor in enumerate(anchors):
            span = slice(similarity.indptr[i], similarity.indptr[i + 1])
            neighbors, values = similarity.indices[span], similarity.data[span]
            keep = neighbors != anchor
            neighbors, values = neighbors[keep], values[keep]
            if len(neighbors):
                top = np.lexsort((items[neighbors], -values))[:candidates.shape[1]]
                candidates[anchor, :len(top)] = neighbors[top]
                source[anchor] = 1
            else:
                top = popular[popular != anchor][:candidates.shape[1]]
                candidates[anchor, :len(top)] = top
                source[anchor] = 2

    anchors, columns = np.nonzero(candidates >= 0)
    neighbors = candidates[anchors, columns]
    title_cosine = np.empty(len(anchors), dtype=np.float32)
    graph_weight = np.empty(len(anchors), dtype=np.float32)
    for first in range(0, len(anchors), 50_000):
        chunk = slice(first, first + 50_000)
        a, b = anchors[chunk], neighbors[chunk]
        title_cosine[chunk] = np.asarray(title_vectors[a].multiply(title_vectors[b]).sum(axis=1)).ravel()
        graph_weight[chunk] = np.asarray(graph[a, b]).ravel()
    return pd.DataFrame({
        "anchor_id": items[anchors], "item_id": items[neighbors],
        "source": pd.Categorical.from_codes(source[anchors], ["ppr", "title", "popular"]),
        "ppr_score": ppr_scores[anchors, columns], "title_cosine": title_cosine,
        "candidate_likes_log": np.log1p(popularity[neighbors]), "graph_weight_log": np.log1p(graph_weight),
    })
