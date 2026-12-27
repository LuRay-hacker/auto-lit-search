from __future__ import annotations

import numpy as np

from autolit.core import Preference, RankerParams, final_scores, interleave, ranker_version


def ev(novelty, extension):
    return {"novelty": novelty, "extension": extension}


def test_equal_weights_and_preference():
    evaluations = {1: ev(9, 1), 2: ev(1, 9), 3: ev(5, 5)}
    scores = final_scores(evaluations, RankerParams())
    assert scores[1] == scores[2] == scores[3]
    liked = final_scores(
        evaluations, RankerParams(final_preference_weight=1), {1: 0.1, 2: 0.9, 3: 0.5}
    )
    assert liked[2] > liked[3] > liked[1]
    # 沒有偏好資料時，偏好權重不影響分數。
    assert final_scores(evaluations, RankerParams(final_preference_weight=1)) == scores


def test_interleave_is_reproducible_and_marks_shared():
    picks = interleave([1, 2, 3, 4], [1, 5, 6, 7], 4, seed=3)
    assert picks == interleave([1, 2, 3, 4], [1, 5, 6, 7], 4, seed=3)
    assert len(dict(picks)) == 4 and dict(picks)[1] == "both"
    assert all(o == ("active" if p < 5 else "candidate") for p, o in picks if p != 1)
    assert len(interleave([1], [1], 4, seed=0)) == 1


def test_initial_version_has_default_params(db):
    assert ranker_version(db, "active").params == RankerParams()
    assert ranker_version(db, "candidate") is None


def test_preference_survives_storage():
    params = RankerParams(preference=Preference(embedding_model="m", coef=[1, -1], intercept=0.5))
    restored = RankerParams.model_validate_json(params.model_dump_json())
    assert restored.preference.scores({7: np.array([2, 1], dtype=np.float32)}) == {7: 1.5}
