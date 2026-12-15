from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.sparse import csr_matrix


def build_item_graph(likes, *, min_common=2, top_neighbors=20):
    counts = likes.T.tocsr() @ likes
    counts.setdiag(0)
    counts.data[counts.data < min_common] = 0
    counts.eliminate_zeros()

    indices, weights, indptr = [], [], [0]
    for i in range(counts.shape[0]):
        span = slice(counts.indptr[i], counts.indptr[i + 1])
        neighbors, common = counts.indices[span], counts.data[span]
        top = np.lexsort((neighbors, -common))[:top_neighbors]
        indices.extend(neighbors[top])
        weights.extend(common[top])
        indptr.append(len(indices))
    return csr_matrix((np.asarray(weights, dtype=np.float32), indices, indptr), shape=counts.shape)


def pagerank(scaled_transition_t, starts, dangling, alpha, tolerance, max_steps):
    columns = np.arange(len(starts))
    rank = np.zeros((scaled_transition_t.shape[0], len(starts)), dtype=scaled_transition_t.dtype)
    rank[starts, columns] = 1
    for _ in range(max_steps):
        updated = scaled_transition_t @ rank
        updated[starts, columns] += 1 - alpha + alpha * rank[dangling].sum(axis=0)
        change = np.abs(updated - rank).sum(axis=0).max()
        rank = updated
        if change < tolerance:
            break
    return rank


def build_ppr_lists(adjacency, item_ids, *, top_k=100, alpha=0.85, batch_size=32,
                    tolerance=1e-6, max_steps=100, workers=1):
    item_ids = np.asarray(item_ids)
    size = len(item_ids)
    if adjacency.shape != (size, size):
        raise ValueError("Граф должен содержать по строке и столбцу на каждый item_id.")
    if not 0 <= alpha < 1 or min(top_k, batch_size, max_steps, tolerance, workers) <= 0:
        raise ValueError("Нужны положительные параметры обхода и alpha в диапазоне [0, 1).")

    adjacency = adjacency.tocsr()
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    dtype = np.float32 if tolerance >= 1e-6 else np.float64
    weights = np.divide(alpha, degree, out=np.zeros(size, dtype=dtype), where=degree > 0)
    transition_t = adjacency.astype(dtype).multiply(weights[:, None]).T.tocsr()

    has_incoming = np.bincount(adjacency.indices, minlength=size) > 0
    incoming = np.flatnonzero(has_incoming)
    incoming_transition = transition_t[incoming][:, incoming]
    anchors = np.flatnonzero(degree > 0)
    candidates = np.full((size, top_k), -1, dtype=np.int32)
    scores = np.zeros((size, top_k), dtype=dtype)

    def solve(batch):
        if has_incoming[batch[0]]:
            nodes = incoming
            transition = incoming_transition
            starts = np.searchsorted(nodes, batch)
        else:
            nodes = np.concatenate((incoming, batch))
            transition = transition_t[nodes][:, nodes]
            starts = len(incoming) + np.arange(len(batch))

        dangling = np.flatnonzero(degree[nodes] == 0)
        rank = pagerank(transition, starts, dangling, alpha, tolerance, max_steps)
        rank[starts, np.arange(len(batch))] = 0
        k = min(top_k, len(nodes))
        for anchor, column in zip(batch, rank.T, strict=True):
            threshold = np.partition(column, -k)[-k]
            possible = np.flatnonzero((column > 0) & (column >= threshold))
            order = np.lexsort((item_ids[nodes[possible]], -column[possible]))[:k]
            top = possible[order]
            candidates[anchor, :len(top)] = nodes[top]
            scores[anchor, :len(top)] = column[top]

    reachable = has_incoming[anchors]
    groups = (anchors[reachable], anchors[~reachable])
    batches = (group[start:start + batch_size]
               for group in groups for start in range(0, len(group), batch_size))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(solve, batches))

    return candidates, scores
