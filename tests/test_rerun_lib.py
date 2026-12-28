"""Tests for the evaluation helpers used by experiments/rerun_2026_12 (numpy only, no models)."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "rerun_2026_12"))
import rerun_lib as R  # noqa: E402


def _images():
    data = json.loads((ROOT / "data" / "metadata" / "image_dataset.json").read_text(encoding="utf-8"))
    return data


def test_dedup_merges_duplicated_coco_images():
    v2, rep = R.build_dataset_v2(_images(), {})
    assert rep["n_images"] == 1916
    assert len(rep["removed_rows"]) == 84
    # every query category keeps its 20 + 20 sampled images after merging
    for stats in rep["positives_per_class"].values():
        assert stats["normal"] == 20 and stats["all_sampled"] == 40


def test_relevance_views():
    v2, _ = R.build_dataset_v2(_images(), {})
    ims = v2["images"]
    # pretend one pizza image also contains a chair
    pizza = next(y for y in ims if y["label"] == "pizza" and y["type"] == "fine-grained")
    pizza["labels_all"] = sorted(set(pizza["labels_all"]) | {"chair"})
    pos_i, valid_i = R.relevance(ims, "chair", "ignore")
    pos_m, valid_m = R.relevance(ims, "chair", "multi")
    idx = pizza["id"]
    assert not pos_i[idx] and not valid_i[idx]  # left out in the ignore view
    assert pos_m[idx] and valid_m[idx]          # positive in the multi view
    assert pos_m.sum() == pos_i.sum() + 1


def test_best_f1_threshold_and_topk():
    scores = np.array([0.9, 0.8, 0.7, 0.2, 0.1])
    rel = np.array([1, 1, 0, 0, 0], bool)
    best = R.best_f1_threshold(scores, rel)
    assert best["f1"] == 1.0
    assert R.topk_precision(scores, rel, ks=(1, 3)) == {"P@1": 1.0, "P@3": 2 / 3}


def test_fuse_normalises_each_vector_first():
    np.testing.assert_allclose(R.fuse([[1, 0], [0, 1], [0, 2]]), np.array([1, 2]) / np.sqrt(5))


def test_fuse_image_text_gives_text_half_the_weight():
    text = np.array([1.0, 0.0])
    one = R.fuse_image_text([[0, 1]], text)
    ten = R.fuse_image_text([[0, 1]] * 10, text)
    np.testing.assert_allclose(one, np.array([1, 1]) / np.sqrt(2))
    np.testing.assert_allclose(ten, one)          # the text weight does not shrink as references are added


def test_kmeans_refs_returns_pool_members():
    rng = np.random.default_rng(0)
    feats = rng.normal(size=(30, 8))
    pool = np.arange(10, 30)
    for k, n in [(1, 2), (2, 2)]:
        picks = R.kmeans_refs(feats, pool, k, n, seed=0)
        assert len(picks) == n and set(picks) <= set(pool.tolist())


def test_intent_normalisation_and_scoring():
    gold = {"问题": ["请展示三张椅子的图片。"], "是否需要图像检索": 1, "问题类型": ["文搜图"],
            "检索类别": ["椅子"], "检索方式": ["TopK", 3]}
    output = ('{"问题": ["x"], "是否需要图像检索": "1", "问题类型": ["通过文字提取需求检索图片"], '
              '"检索类别": ["椅子"], "检索方式": ["TopK", "3"]}')
    g = R.normalize_intent(gold)
    p = R.normalize_intent(R.parse_model_output("answer: " + output))
    assert g == p == (1, "文搜图", "椅子", ("TopK", 3))
    res = R.intent_prf([g], [None])
    assert res["parse_fail"] == 1 and res["exact_match"] == 0.0


def test_intent_dedup():
    # the rerun uses the original Chinese-language intent file; a tiny inline sample keeps the test self-contained
    def item(q, need, qtype, cat, mode):
        return {"问题": [q], "是否需要图像检索": need, "问题类型": qtype, "检索类别": cat, "检索方式": mode}
    data = {
        "文搜图": [item("a", 1, ["文搜图"], ["椅子"], ["卡阈值"]), item("a", 1, ["文搜图"], ["椅子"], ["卡阈值"]),
                 item("b", 1, ["文搜图"], ["杯子"], ["TopK", 2])],
        "图搜图": [item("b", 1, ["图搜图"], ["杯子"], ["TopK", 2])],  # same question, different answer
        "不需要图像检索": [item("c", 0, [], [], [])],
    }
    clean, conflicts = R.dedup_intent(data)
    assert conflicts == ["b"]
    assert {k: len(v) for k, v in clean.items()} == {"文搜图": 1, "图搜图": 0, "不需要图像检索": 1}


def test_vqa_label_prf():
    golds = [["椅子"], ["沙发"], ["杯子", "椅子"], ["狗"]]
    preds = [["椅子"], ["椅子"], ["杯子"], ["狗", "草地"]]
    res = R.vqa_label_prf(golds, preds)
    assert res["chair"]["precision"] == 0.5 and res["chair"]["recall"] == 0.5
    assert res["cup"]["f1"] == 1.0
    assert res["exact_match"] == 0.5  # "草地" is outside the gold vocabulary and ignored
    assert res["n"] == 4


def test_intent_field_accuracy():
    g1 = R.normalize_intent({"是否需要图像检索": 1, "问题类型": "文搜图", "检索类别": "椅子", "检索方式": ["TopK", 3]})
    g2 = R.normalize_intent({"是否需要图像检索": 1, "问题类型": "图搜图", "检索类别": "", "检索方式": "卡阈值"})
    g3 = R.normalize_intent({"是否需要图像检索": 0})
    wrong_k = R.normalize_intent({"是否需要图像检索": 1, "问题类型": "文搜图", "检索类别": "椅子", "检索方式": ["TopK", 5]})
    acc = R.intent_field_accuracy([g1, g2, g3], [wrong_k, None, g3])
    assert acc["n"] == 3 and acc["n_retrieval"] == 2
    assert abs(acc["needs_retrieval"] - 2 / 3) < 1e-9          # the unparseable answer counts as wrong
    assert acc["query_type"] == 0.5 and acc["category"] == 0.5 and acc["search_mode"] == 0.0


def test_vqa_bad_cases():
    golds = [["椅子"], ["椅子"], ["椅子"], ["沙发"], ["碗"], ["杯子"]]
    preds = [["沙发"], ["书架"], [], ["椅子"], ["椅子"], ["杯子"]]
    b = R.vqa_bad_cases(golds, preds)
    assert b["chair"]["missed"] == {"hard_negative": [0], "other_label": [1], "empty": [2]}
    assert b["chair"]["false_alarm"] == {"hard_negative": [3], "other": [4]}
    assert b["cup"]["missed"] == {"hard_negative": [], "other_label": [], "empty": []}

