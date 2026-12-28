"""Shared code for the 2026-12 rerun: data cleaning, retrieval evaluation,
K-means reference selection, label-level evaluation and intent evaluation.

Depends on numpy only; model loading and inference live in the notebooks.
Chinese strings are data (category names and the intent-schema field names
used by the dataset), not comments.
"""
import json
import re
from collections import OrderedDict, defaultdict

import numpy as np

# English name -> (Chinese name used in prompts and labels, COCO category id)
CATS = OrderedDict([
    ("chair", ("椅子", 62)), ("cup", ("杯子", 47)), ("bicycle", ("自行车", 2)),
    ("skateboard", ("滑板", 41)), ("oven", ("烤箱", 79)),
    ("couch", ("沙发", 63)), ("bowl", ("碗", 51)), ("motorcycle", ("摩托车", 4)),
    ("snowboard", ("滑雪板", 36)), ("microwave", ("微波炉", 78)),
    ("cat", ("猫", 17)), ("donut", ("甜甜圈", 60)), ("keyboard", ("键盘", 76)),
    ("orange", ("橙子", 55)), ("pizza", ("披萨", 59)),
])
POS = ["chair", "cup", "bicycle", "skateboard", "oven"]
CN = {k: v[0] for k, v in CATS.items()}
CN2EN = {v[0]: k for k, v in CATS.items()}
# Each query category and the hard negative it was paired with in the benchmark
HARD = {"chair": "couch", "cup": "bowl", "bicycle": "motorcycle", "skateboard": "snowboard", "oven": "microwave"}


# ---------------------------------------------------------------- 1. data cleaning
def coco_labels_by_image(coco_ann_files):
    """Read COCO instances_*.json; return {image_id: set(english category)} for the 15 study categories."""
    id2en = {v[1]: k for k, v in CATS.items()}
    out = defaultdict(set)
    for f in coco_ann_files:
        ann = json.load(open(f))
        for a in ann["annotations"]:
            en = id2en.get(a["category_id"])
            if en:
                out[a["image_id"]].add(en)
    return out


def build_dataset_v2(dataset, coco_img_labels):
    """Remove duplicated COCO images and attach two label sets to every image.

    - sampled_labels: the categories the image was sampled for (several if it was duplicated)
    - labels_all: sampled_labels plus every study category present in the COCO annotations
      (equal to sampled_labels for ImageNet images)
    When one COCO image appears under several categories, only its first row is kept.
    """
    seen, images, report = {}, [], {"removed_rows": [], "gained_labels": 0}
    for x in dataset["images"]:
        fn = x["file_name"]
        x = dict(x, label=x.get("label") or x.get("category"))  # original ("label") or released ("category") metadata
        if fn in seen:
            report["removed_rows"].append({"id": x["id"], "file_name": fn, "label": x["label"],
                                           "kept_id": seen[fn]})
            kept = images[seen[fn]]  # merge the duplicate's sampled category into the kept row
            kept["sampled_labels"] = sorted(set(kept["sampled_labels"]) | {x["label"]})
            kept["labels_all"] = sorted(set(kept["labels_all"]) | {x["label"]})
            continue
        y = dict(x)
        labels = {x["label"]}
        if x["type"] == "fine-grained":
            img_id = int(re.search(r"(\d+)", fn).group(1))
            labels |= coco_img_labels.get(img_id, set())
        y["sampled_labels"] = [x["label"]]
        y["labels_all"] = sorted(labels)
        y["orig_id"] = x["id"]
        y["id"] = len(images)
        seen[fn] = y["id"]
        images.append(y)
    # number of positives per query category
    stats = {}
    for c in POS:
        stats[c] = {
            "normal": sum(1 for y in images if y["type"] == "normal" and c in y["sampled_labels"]),
            "all_sampled": sum(1 for y in images if c in y["sampled_labels"]),
            "all_multilabel": sum(1 for y in images if c in y["labels_all"]),
        }
    report["gained_labels"] = sum(1 for y in images if len(y["labels_all"]) > 1)
    report["n_images"] = len(images)
    report["positives_per_class"] = stats
    return {"images": images, "cats": CATS}, report


def subset_mask(images, subset):
    """subset: 'normal' keeps ImageNet images only; 'all' keeps everything."""
    return np.array([subset == "all" or y["type"] == "normal" for y in images])


MODES = ("ignore", "multi")


def relevance(images, cat, mode="ignore"):
    """Return two boolean arrays: (positive, counted in the evaluation).

    ignore (primary): positives are the images sampled for `cat`. Images that contain `cat`
        but were sampled for another category are left out of the evaluation, so they count
        neither as hits nor as false positives. Keeps the original 1:9 design.
    multi (secondary): every image that contains `cat` according to COCO is a positive and
        all images are counted.
    """
    if mode == "ignore":
        pos = np.array([cat in y["sampled_labels"] for y in images])
        valid = np.array([(cat in y["sampled_labels"]) or (cat not in y["labels_all"]) for y in images])
    elif mode == "multi":
        pos = np.array([cat in y["labels_all"] for y in images])
        valid = np.ones(len(images), bool)
    else:
        raise ValueError(mode)
    return pos, valid


# ---------------------------------------------------------------- 2. retrieval evaluation
def best_f1_threshold(scores, rel, n_thr=200):
    """Same as the original experiment: sweep n_thr evenly spaced thresholds over [min, max] and keep the best F1."""
    scores, rel = np.asarray(scores, float), np.asarray(rel, bool)
    best = dict(threshold=0.0, precision=0.0, recall=0.0, f1=0.0)
    for t in np.linspace(scores.min(), scores.max(), n_thr):
        pred = scores >= t
        tp = int((pred & rel).sum()); fp = int((pred & ~rel).sum()); fn = int((~pred & rel).sum())
        if tp == 0:
            continue
        p, r = tp / (tp + fp), tp / (tp + fn)
        f1 = 2 * p * r / (p + r)
        if f1 > best["f1"]:
            best = dict(threshold=float(t), precision=p, recall=r, f1=f1)
    return best


def topk_precision(scores, rel, ks=(1, 5, 10, 20)):
    order = np.argsort(-np.asarray(scores, float), kind="stable")
    rel = np.asarray(rel, bool)[order]
    return {f"P@{k}": float(rel[:k].mean()) for k in ks}


def eval_one(scores, images, cat, subset, exclude=(), mode="ignore"):
    """Evaluate one query category on `subset`, excluding reference images and images not counted under `mode`."""
    pos, valid = relevance(images, cat, mode)
    keep = subset_mask(images, subset) & valid
    keep[list(exclude)] = False
    s, r = np.asarray(scores)[keep], pos[keep]
    out = best_f1_threshold(s, r)
    out.update(topk_precision(s, r))
    out["n_pos"], out["n_gallery"] = int(r.sum()), int(keep.sum())
    return out


def mean_over_classes(per_class):
    keys = [k for k in next(iter(per_class.values())) if k not in ("n_pos", "n_gallery")]
    return {k: float(np.mean([per_class[c][k] for c in per_class])) for k in keys}


def l2n(x, axis=-1):
    x = np.asarray(x, float)
    return x / np.linalg.norm(x, axis=axis, keepdims=True)


def fuse(vectors):
    """Average several reference-image features: L2-normalise each, sum, then normalise the sum."""
    return l2n(np.sum(l2n(np.atleast_2d(vectors)), axis=0))


def fuse_image_text(image_vectors, text_vector):
    """Image+text query as assignment 2 (4.4) describes: average the reference-image features,
    then average the result with the text feature.

    Both parts are unit vectors before the second average, so text and images weigh 1/2 each,
    whatever the number of reference images. (The original experiment summed all n + 1 vectors,
    so the text weighed only 1/(n+1).)
    """
    return l2n(fuse(image_vectors) + l2n(np.ravel(text_vector)))


def max_label_scores(query, label_feats):
    """Fine-grained retrieval: an image's score is the max cosine between the query and any of its labels.

    label_feats: list of [n_labels, d] arrays; an all-zero [1, d] row when the image has no label.
    """
    q = l2n(query)
    return np.array([float(np.max(f @ q)) for f in label_feats])


# ---------------------------------------------------------------- 3. reference image selection
def random_refs(images, cat, n, seed):
    """Randomly draw n reference images from the category's ImageNet images."""
    pool = [y["id"] for y in images if y["type"] == "normal" and y["label"] == cat]
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(pool, size=n, replace=False).tolist())


def _kmeans(X, k, seed, n_init=10, iters=100):
    """K-means with k-means++ init and n_init restarts (same defaults as scikit-learn)."""
    rng = np.random.default_rng(seed)
    best, best_inertia = None, np.inf
    for _ in range(n_init):
        c = [X[rng.integers(len(X))]]
        for _ in range(1, k):
            d2 = np.min(((X[:, None] - np.array(c)[None]) ** 2).sum(-1), axis=1)
            probs = d2 / d2.sum() if d2.sum() > 0 else None  # identical points: fall back to uniform
            c.append(X[rng.choice(len(X), p=probs)])
        c = np.array(c)
        for _ in range(iters):
            lab = np.argmin(((X[:, None] - c[None]) ** 2).sum(-1), axis=1)
            new = np.array([X[lab == j].mean(0) if (lab == j).any() else c[j] for j in range(k)])
            if np.allclose(new, c):
                break
            c = new
        inertia = ((X - c[lab]) ** 2).sum()
        if inertia < best_inertia:
            best, best_inertia = c, inertia
    return best


def kmeans_refs(feats, pool_ids, k, n_pick, seed):
    """Run K-means on the features of `pool_ids` and pick n_pick images close to the centres.

    k = 1: the n_pick images nearest to the single centre (most typical images);
    k = n_pick: the nearest image to each centre (covers different appearances).
    """
    X = l2n(feats[pool_ids])
    centers = _kmeans(X, k, seed)
    d = np.linalg.norm(X[:, None, :] - centers[None], axis=-1)  # [n, k]
    if k == 1:
        picks = np.argsort(d[:, 0])[:n_pick]
    else:
        assert k == n_pick, "when k > 1, k must equal n_pick (one image per centre)"
        picks, used = [], set()
        for j in range(k):
            for i in np.argsort(d[:, j]):
                if i not in used:
                    picks.append(i); used.add(i); break
    return sorted(int(pool_ids[i]) for i in picks)


# ---------------------------------------------------------------- 4. label-level evaluation (LoRA model selection)
def label_level_prf(images, label_key, subset="all", mode="multi"):
    """A label prediction is positive when the category's Chinese name is among the model's labels.

    Defaults to the multi view (an object that is in the image should be labelled);
    the ignore view matches the retrieval evaluation.
    """
    sub = subset_mask(images, subset)
    res = {}
    for c in POS:
        pos, valid = relevance(images, c, mode)
        tp = fp = fn = 0
        for y, k, gold in zip(images, sub & valid, pos):
            if not k:
                continue
            pred = CN[c] in (y.get(label_key) or [])
            tp += pred and gold; fp += pred and not gold; fn += gold and not pred
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        res[c] = dict(precision=p, recall=r, f1=2 * p * r / (p + r) if p + r else 0.0)
    res["mean"] = {m: float(np.mean([res[c][m] for c in POS])) for m in ("precision", "recall", "f1")}
    return res


def vqa_label_prf(golds, preds, names=None):
    """Label-level P/R/F1 on the VQA validation / test split.

    golds: gold Chinese category names per image; preds: the model's labels per image.
    A category counts as predicted when its Chinese name is among the labels (as in label_level_prf).
    Reported per query category and as their mean; exact_match compares the full sets
    restricted to `names` (default: every name that occurs in the gold labels).
    """
    vocab = set(names) if names else {n for g in golds for n in g}
    res = {}
    for c in POS:
        tp = fp = fn = 0
        for g, pr in zip(golds, preds):
            gold, pred = CN[c] in g, CN[c] in (pr or [])
            tp += pred and gold; fp += pred and not gold; fn += gold and not pred
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        res[c] = dict(precision=p, recall=r, f1=2 * p * r / (p + r) if p + r else 0.0)
    res["mean"] = {m: float(np.mean([res[c][m] for c in POS])) for m in ("precision", "recall", "f1")}
    res["exact_match"] = float(np.mean([set(g) & vocab == set(pr or []) & vocab for g, pr in zip(golds, preds)]))
    res["n"] = len(golds)
    return res


def vqa_bad_cases(golds, preds):
    """Sort the label errors on a VQA split into buckets, for the bad case analysis (assignment 3).

    For each query category c:
      missed (gold has c, the labels do not):
        hard_negative  the labels name c's paired hard negative instead (chair -> couch)
        other_label    the labels name something else
        empty          no label at all (format failure, or nothing recognised)
      false_alarm (the labels have c, gold does not):
        hard_negative  the image's gold labels include c's paired hard negative
        other          anything else
    Returns, per category, the image indices in each bucket (indices into golds / preds).
    Which of the four error types of the original analysis an image shows (similar object,
    off-centre, unusual shape, occluded) needs a look at the image; the notebook shows them.
    """
    res = {}
    for c in POS:
        name, hard = CN[c], CN[HARD[c]]
        missed = {"hard_negative": [], "other_label": [], "empty": []}
        false_alarm = {"hard_negative": [], "other": []}
        for i, (g, pr) in enumerate(zip(golds, preds)):
            pr = pr or []
            if name in g and name not in pr:
                key = "empty" if not pr else "hard_negative" if hard in pr else "other_label"
                missed[key].append(i)
            elif name in pr and name not in g:
                false_alarm["hard_negative" if hard in g else "other"].append(i)
        res[c] = {"missed": missed, "false_alarm": false_alarm}
    return res


# ---------------------------------------------------------------- 5. intent recognition
QTYPE_MAP = {"通过文字提取需求检索图片": "文搜图", "通过图片提取需求检索图片": "图搜图",
             "文搜图": "文搜图", "图搜图": "图搜图"}
# Intent groups as named in the dataset: text-to-image, image-to-image, no retrieval.
GROUPS = ["文搜图", "图搜图", "不需要图像检索"]


def dedup_intent(data):
    """Keep the first occurrence of each question; drop questions whose gold answers disagree and return them for review."""
    answers = defaultdict(set)
    for g in GROUPS:
        for x in data[g]:
            ans = json.dumps({k: x[k] for k in x if k != "问题"}, ensure_ascii=False, sort_keys=True)
            answers[x["问题"][0]].add(ans)
    conflicts = sorted(q for q, a in answers.items() if len(a) > 1)
    out, seen = {g: [] for g in GROUPS}, set()
    for g in GROUPS:
        for x in data[g]:
            q = x["问题"][0]
            if q in seen or q in conflicts:
                continue
            seen.add(q); out[g].append(x)
    return out, conflicts


def _first(v):
    if isinstance(v, list):
        v = [t for t in v if t not in ("", None)]
        return v[0] if v else ""
    return "" if v is None else v


def normalize_intent(x):
    """Normalise a gold or predicted answer to (needs_retrieval, query_type, category, search_mode)."""
    if x is None:
        return None
    need = _first(x.get("是否需要图像检索", ""))
    try:
        need = int(str(need).strip())
    except ValueError:
        need = -1
    qtype = QTYPE_MAP.get(str(_first(x.get("问题类型", ""))).strip(), "")
    cat = str(_first(x.get("检索类别", ""))).strip()
    if cat not in CN2EN:
        cat = ""
    m = x.get("检索方式", "")
    if isinstance(m, str):
        m = [m] if m else []
    m = [t for t in m if t not in ("", None)]
    if not m:
        method = ()
    elif str(m[0]).strip() == "卡阈值":
        method = ("卡阈值",)
    elif str(m[0]).strip().lower().startswith("topk"):
        k = m[1] if len(m) > 1 else re.sub(r"\D", "", str(m[0]))
        k = re.sub(r"\D", "", str(k))
        method = ("TopK", int(k) if k else -1)
    else:
        method = (str(m[0]).strip(),)
    return (need, qtype, cat, method)


def parse_model_output(text):
    """As in the original experiment: parse the first {...} in the output as JSON; None on failure."""
    m = re.search(r"\{[^{}]*\}", text, re.S)
    if not m:
        return None
    s = m.group()
    for cand in (s, s.replace("'", '"')):
        try:
            return json.loads(cand)
        except json.JSONDecodeError:
            pass
    return None


def intent_group(t):
    if t is None:
        return None
    if t[0] == 0:
        return "不需要图像检索"
    return t[1] or None


def intent_prf(golds, preds):
    """golds/preds: lists of 4-tuples (None for unparseable predictions).

    TP: gold is this group and all four fields match; FN: gold is this group but some field differs;
    FP: gold is another group but the predicted group is this one (other fields ignored).
    """
    res = {}
    for g in GROUPS:
        tp = fn = fp = 0
        for gt, pr in zip(golds, preds):
            gg, pg = intent_group(gt), intent_group(pr)
            if gg == g:
                if pr == gt:
                    tp += 1
                else:
                    fn += 1
            elif pg == g:
                fp += 1
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        res[g] = dict(precision=p, recall=r, f1=2 * p * r / (p + r) if p + r else 0.0, n=tp + fn)
    res["mean_f1"] = float(np.mean([res[g]["f1"] for g in GROUPS]))
    res["exact_match"] = float(np.mean([p == g for g, p in zip(golds, preds)]))
    res["parse_fail"] = int(sum(p is None for p in preds))
    return res


def intent_field_accuracy(golds, preds):
    """Accuracy of each output field (assignment 3, 1.3: retrieval decision, category, search mode).

    needs_retrieval is scored on every question; query_type, category and search_mode (K included)
    on the questions whose gold answer needs retrieval. Unparseable predictions count as wrong.
    """
    def acc(idx, f):
        return float(np.mean([preds[i] is not None and preds[i][f] == golds[i][f] for i in idx])) if idx else 0.0
    every = list(range(len(golds)))
    ret = [i for i, g in enumerate(golds) if g is not None and g[0] == 1]
    return {"needs_retrieval": acc(every, 0), "query_type": acc(ret, 1), "category": acc(ret, 2),
            "search_mode": acc(ret, 3), "n": len(every), "n_retrieval": len(ret)}
