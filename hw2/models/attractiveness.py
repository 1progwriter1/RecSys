import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.ensemble import HistGradientBoostingClassifier

from .data import user_ratings_row
from .i2i import PPR_FEATURES

ATTR_FEATURES = [*PPR_FEATURES, "relevance_score"]
RANK_FEATURES = ["max_attractiveness", "max_relevance", "anchor_count"]


def rated_pairs(likes, ratings, pairs, catalog):
    rows = catalog.get_indexer(pairs["anchor_id"])
    columns = catalog.get_indexer(pairs["item_id"])
    pair_ids = np.arange(1, len(pairs) + 1, dtype=np.int32)
    pair_lookup = csr_matrix((pair_ids, (rows, columns)), shape=(len(catalog), len(catalog)))
    examples = []
    for user in range(ratings.shape[0]):
        anchors, _ = user_ratings_row(likes, user)
        items, labels = user_ratings_row(ratings, user)
        binary = (labels == 0) | (labels == 1)
        items, labels = items[binary], labels[binary]
        if not len(anchors) or not len(items):
            continue
        matches = pair_lookup[anchors][:, items].toarray()
        left, right = np.nonzero(matches)
        if len(left):
            examples.append(np.column_stack((np.full(len(left), user, dtype=np.int32), anchors[left],
                                             items[right], matches[left, right] - 1, labels[right])))
    return pd.DataFrame(np.concatenate(examples), columns=["user", "anchor", "item", "pair", "rating"])


def fit_attractiveness(examples, pairs, seed):
    model = HistGradientBoostingClassifier(max_leaf_nodes=15, early_stopping=False, random_state=seed)
    features = pairs[ATTR_FEATURES].iloc[examples["pair"]]
    model.fit(features, examples["rating"])
    return model


def fit_user_ranker(examples, pairs, seed):
    training = examples.join(pairs[["attractiveness", "relevance_score"]].reset_index(drop=True), on="pair")
    training = training.groupby(["user", "item"], as_index=False, sort=False).agg(
        max_attractiveness=("attractiveness", "max"), max_relevance=("relevance_score", "max"),
        anchor_count=("anchor", "size"), rating=("rating", "first"),
    )
    model = HistGradientBoostingClassifier(max_leaf_nodes=15, early_stopping=False, random_state=seed)
    model.fit(training[RANK_FEATURES], training["rating"])
    return model, training


def compare_orders(examples, pairs):
    keys = ["user", "anchor"]
    groups = examples.groupby(keys)["rating"]
    rated = examples[groups.transform("nunique") == 2]
    rated = rated.join(pairs[["relevance_score", "attractiveness"]].reset_index(drop=True), on="pair")

    def dcg(score):
        ordered = rated.sort_values([*keys, score, "item"], ascending=[True, True, False, True])
        positions = ordered.groupby(keys).cumcount().to_numpy()
        gains = np.where(positions < 10, ordered["rating"] / np.log2(positions + 2), 0)
        return ordered.assign(gain=gains).groupby(keys)["gain"].sum()

    ideal = dcg("rating")
    results = pd.Series({"Релевантность": (dcg("relevance_score") / ideal).mean(),
                         "Аттрактивность": (dcg("attractiveness") / ideal).mean()}, name="NDCG@10")
    return results, len(ideal), groups.ngroups
