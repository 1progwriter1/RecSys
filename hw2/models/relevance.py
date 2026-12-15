import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import precision_recall_curve
from torch.nn import functional as F

E5_MODEL = "intfloat/multilingual-e5-small"
E5_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"


@torch.inference_mode()
def encode_text(texts, *, model_dir, cache_dir, batch_size, max_length):
    from transformers import AutoModel, AutoTokenizer

    local = (model_dir / "model.safetensors").is_file()
    model_id = str(model_dir) if local else E5_MODEL
    options = {"local_files_only": True} if local else {"revision": E5_REVISION, "cache_dir": cache_dir}
    tokenizer = AutoTokenizer.from_pretrained(model_id, **options)
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    model = AutoModel.from_pretrained(model_id, use_safetensors=True, **options).eval().to(device)
    result = []
    for first in range(0, len(texts), batch_size):
        batch_texts = [f"query: {text}" for text in texts[first:first + batch_size]]
        tokens = tokenizer(batch_texts, padding=True, truncation=True, max_length=max_length,
                           return_tensors="pt").to(device)
        state = model(**tokens).last_hidden_state
        mask = tokens["attention_mask"].unsqueeze(-1)
        pooled = (state * mask).sum(dim=1) / mask.sum(dim=1)
        result.append(F.normalize(pooled).cpu().numpy())
    return np.concatenate(result)


def label_pairs(pairs, metadata, semantic, *, positive, negative):
    text = metadata["text"]
    if not text.str.contains(r"\w\w").any():
        raise ValueError("В каталоге отсутствует текст для лексической разметки.")
    lexical = TfidfVectorizer(
        analyzer="word", ngram_range=(1, 2), max_features=80_000, dtype=np.float32,
    ).fit_transform(text)
    a = metadata.index.get_indexer(pairs["anchor_id"])
    b = metadata.index.get_indexer(pairs["item_id"])
    lexical_cosine = np.empty(len(pairs), dtype=np.float32)
    semantic_cosine = np.empty(len(pairs), dtype=np.float32)
    for first in range(0, len(pairs), 5_000):
        chunk = slice(first, first + 5_000)
        left, right = a[chunk], b[chunk]
        lexical_cosine[chunk] = np.asarray(lexical[left].multiply(lexical[right]).sum(axis=1)).ravel()
        semantic_cosine[chunk] = np.einsum("ij,ij->i", semantic[left], semantic[right])
    has_text = text.ne("").to_numpy()
    present = has_text[a] & has_text[b]
    label = np.full(len(pairs), -1, dtype=np.int8)
    label[present & (lexical_cosine >= positive[0]) & (semantic_cosine >= positive[1])] = 1
    label[present & (lexical_cosine <= negative[0]) & (semantic_cosine <= negative[1])] = 0
    return pairs.assign(teacher_label=label,
                        teacher_lexical=np.where(present, lexical_cosine, np.nan),
                        teacher_semantic=np.where(present, semantic_cosine, np.nan))


def train_relevance(pairs, catalog, seed, features):
    a = catalog.get_indexer(pairs["anchor_id"])
    b = catalog.get_indexer(pairs["item_id"])
    pair_key = np.minimum(a, b) * len(catalog) + np.maximum(a, b)
    keys, inverse = np.unique(pair_key, return_inverse=True)
    fold = np.random.default_rng(seed).choice(
        ["train", "validation", "test"], size=len(keys), p=[0.7, 0.15, 0.15]
    )[inverse]
    known = pairs["teacher_label"].ge(0)
    train = pairs.loc[(fold == "train") & known]
    validation = pairs.loc[(fold == "validation") & known]
    test = pairs.loc[(fold == "test") & known]
    if any(part["teacher_label"].nunique() < 2 for part in (train, validation, test)):
        raise ValueError("Нужны обе псевдометки в каждом разбиении пар. Проверьте пороги и размер каталога.")

    model = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, min_samples_leaf=20,
                                           l2_regularization=1.0, early_stopping=False, random_state=seed)
    model.fit(train[features], train["teacher_label"])
    probabilities = model.predict_proba(validation[features])[:, 1]
    precision, recall, thresholds = precision_recall_curve(validation["teacher_label"], probabilities)
    p, r = precision[:-1], recall[:-1]
    f05 = 1.25 * p * r / np.maximum(0.25 * p + r, 1e-12)
    threshold = float(thresholds[np.argmax(f05)])
    return model, threshold, fold
