import json
from array import array
from random import Random

import numpy as np
from scipy.sparse import csr_matrix


def parse_ratings(value):
    return {int(item): rating for item, rating in json.loads(value.replace("'", '"')).items()}


def split_users(user_ratings, catalog, *, seed, holdout_fraction):
    if not 0 < holdout_fraction < 0.5:
        raise ValueError("Доля каждой отложенной части должна быть между 0 и 0.5.")
    columns = {item: index for index, item in enumerate(catalog)}
    buffers = [(array("i"), array("b"), [0]) for _ in range(4)]
    outside = np.zeros(4, dtype=int)
    totals = np.zeros(4, dtype=int)
    for user, raw in user_ratings[["userId", "trainRatings"]].itertuples(index=False, name=None):
        ratings = parse_ratings(raw)
        events = [(item, ratings[item]) for item in sorted(ratings, key=str)]
        Random(f"{seed}:{user}").shuffle(events)
        held_out = int(len(events) * holdout_fraction)
        history_end = len(events) - 2 * held_out
        attraction_end = history_end + held_out // 2
        train_end = len(events) - held_out
        parts = (events[:history_end], events[history_end:attraction_end],
                 events[attraction_end:train_end], events[train_end:])
        for i, (part, (items, values, offsets)) in enumerate(zip(parts, buffers, strict=True)):
            totals[i] += len(part)
            for item, rating in part:
                position = columns.get(item)
                if position is None:
                    outside[i] += rating == 1
                else:
                    items.append(position)
                    values.append(rating)
            offsets.append(len(items))

    splits = [csr_matrix((np.frombuffer(values, dtype=np.int8),
                          np.frombuffer(items, dtype=np.int32), np.asarray(offsets, dtype=np.int32)),
                         shape=(len(user_ratings), len(catalog)))
              for items, values, offsets in buffers]
    return splits, totals, outside


def user_ratings_row(matrix, user):
    span = slice(matrix.indptr[user], matrix.indptr[user + 1])
    return matrix.indices[span], matrix.data[span]
