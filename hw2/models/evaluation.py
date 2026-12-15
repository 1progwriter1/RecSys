import numpy as np
import pandas as pd

from .attractiveness import RANK_FEATURES
from .data import parse_ratings, user_ratings_row


def item_lists(pairs, catalog, score_columns):
    anchors = catalog.get_indexer(pairs["anchor_id"])
    items = catalog.get_indexer(pairs["item_id"]).astype(np.int32)
    scores = pairs[score_columns].to_numpy(dtype=np.float32)
    sizes = np.bincount(anchors, minlength=len(catalog))
    return np.r_[0, sizes.cumsum()], items, scores


def collect_candidates(anchors, seen, lists):
    offsets, items, scores = lists
    spans = [slice(offsets[anchor], offsets[anchor + 1]) for anchor in anchors]
    if not spans:
        return items[:0], scores[:0], np.empty(0, dtype=int)
    candidates = np.concatenate([items[span] for span in spans])
    values = np.concatenate([scores[span] for span in spans])
    keep = ~np.isin(candidates, seen, kind="table")
    unique, inverse, counts = np.unique(candidates[keep], return_inverse=True, return_counts=True)
    best = np.zeros((len(unique), scores.shape[1]), dtype=np.float32)
    np.maximum.at(best, inverse, values[keep])
    return unique, best, counts


def top_items(items, scores, k):
    return items[np.lexsort((items, -scores))[:k]]


def validation_recall(history, validation, raw, filtered, limit, outside_catalog):
    recalls = []
    known_targets = evaluated_targets = users_without_anchor = 0
    for user in range(history.shape[0]):
        seen, ratings = user_ratings_row(history, user)
        items, labels = user_ratings_row(validation, user)
        targets = items[labels == 1]
        truth = targets[~np.isin(targets, seen, kind="table")]
        known_targets += len(targets) - len(truth)
        if not len(truth):
            continue
        evaluated_targets += len(truth)
        anchors = seen[ratings == 1]
        users_without_anchor += not len(anchors)
        hit_rates = []
        for lists in (raw, filtered):
            candidates, scores, _ = collect_candidates(anchors, seen, lists)
            ranked = top_items(candidates, scores[:, 0], limit)
            hit_rates.append(np.isin(ranked, truth, kind="table").sum() / len(truth))
        recalls.append(hit_rates)
    audit = {"Пользователи в оценке": len(recalls), "Пользователи исключены": history.shape[0] - len(recalls),
             "Пользователи без опорных объектов": users_without_anchor,
             "Допустимые цели": evaluated_targets, "Цели вне каталога": outside_catalog,
             "Ранее оценённые объекты": known_targets}
    return np.mean(recalls, axis=0), audit


def recommend_test(splits, lists, popularity, ranker):
    names = ("Популярность", "i2i по релевантности", "i2i по аттрактивности", "Финальный бустинг")
    user_count = splits[0].shape[0]
    recommendations = {name: np.full((user_count, 10), -1, dtype=np.int32) for name in names}
    by_popularity, by_relevance, by_attraction, by_ranker = recommendations.values()
    popular = top_items(np.arange(len(popularity)), popularity, len(popularity))
    for start in range(0, user_count, 256):
        batch = []
        for user in range(start, min(start + 256, user_count)):
            known = [user_ratings_row(matrix, user) for matrix in splits]
            seen = np.concatenate([items for items, _ in known])
            anchors = np.concatenate([items[ratings == 1] for items, ratings in known])
            head = popular[:len(seen) + 10]
            suggestions = head[~np.isin(head, seen, kind="table")][:10]
            by_popularity[user, :len(suggestions)] = suggestions
            candidates, scores, counts = collect_candidates(anchors, seen, lists)
            relevance, attractiveness = scores.T
            k = min(10, len(candidates))
            by_relevance[user, :k] = top_items(candidates, relevance, k)
            by_attraction[user, :k] = top_items(candidates, attractiveness, k)
            batch.append((user, candidates, np.column_stack((attractiveness, relevance, counts))))

        features = pd.DataFrame(np.concatenate([row[2] for row in batch]), columns=RANK_FEATURES)
        if not len(features):
            continue
        rank_scores = ranker.predict_proba(features)[:, 1]
        offset = 0
        for user, items, _ in batch:
            ranked = top_items(items, rank_scores[offset:offset + len(items)], 10)
            by_ranker[user, :len(ranked)] = ranked
            offset += len(items)
    return recommendations


def test_metrics(raw_test, splits, catalog, recommendations):
    codes = {item: index for index, item in enumerate(catalog)}
    discount = 1 / np.log2(np.arange(2, 12))
    ideal_dcg = np.r_[0, discount.cumsum()]
    metrics = {name: np.zeros(2) for name in recommendations}
    evaluated_users = targets_used = outside_catalog = known_targets = users_without_anchor = 0
    for user, raw in enumerate(raw_test):
        known = [user_ratings_row(matrix, user) for matrix in splits]
        seen = set(np.concatenate([items for items, _ in known]))
        truth = set()
        for item, rating in parse_ratings(raw).items():
            if rating != 1:
                continue
            code = codes.get(item)
            if code is None:
                outside_catalog += 1
            elif code in seen:
                known_targets += 1
            else:
                truth.add(code)
        if not truth:
            continue
        evaluated_users += 1
        targets_used += len(truth)
        users_without_anchor += not any((ratings == 1).any() for _, ratings in known)
        for name, recs in recommendations.items():
            hits = np.fromiter((item in truth for item in recs[user]), dtype=bool, count=10)
            metrics[name] += [hits @ discount / ideal_dcg[min(10, len(truth))], hits.sum() / len(truth)]
    audit = {"Пользователи в оценке": evaluated_users, "Пользователи исключены": len(raw_test) - evaluated_users,
             "Пользователи без опорных объектов": users_without_anchor, "Допустимые цели": targets_used,
             "Цели вне каталога": outside_catalog, "Ранее оценённые объекты": known_targets}
    return pd.DataFrame.from_dict(metrics, orient="index", columns=["NDCG@10", "Recall@10"]) / evaluated_users, audit
