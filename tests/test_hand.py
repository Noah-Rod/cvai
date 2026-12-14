from jass_cv.detector import make_detection
from jass_cv.hand import (
    KNOWN_COUNT_CONF,
    detection_conf,
    diff_hands,
    score_hand,
    select_hand,
    sort_cards,
    stable_hand,
)


def test_select_hand_dedupes_and_limits():
    dets = [
        make_detection(0, 0.6, (0, 0, 10, 10)),
        make_detection(0, 0.9, (5, 5, 15, 15)),
        make_detection(1, 0.7, (0, 0, 10, 10)),
        make_detection(2, 0.3, (0, 0, 10, 10)),
    ]
    assert [(d.class_id, d.confidence) for d in select_hand(dets)] == [(0, 0.9), (1, 0.7), (2, 0.3)]
    assert [d.class_id for d in select_hand(dets, max_cards=2)] == [0, 1]


def test_known_hand_size_detects_with_a_low_threshold():
    # unknown size: the threshold as given; known size: low, so top-N can recover weak cards
    assert detection_conf(0.25, None) == 0.25
    assert detection_conf(0.25, 9) == KNOWN_COUNT_CONF < 0.25
    assert detection_conf(0.01, 9) == 0.01  # never raised


def test_sort_cards_by_suit_then_rank():
    assert sort_cards(["rosen_6", "eicheln_ass", "eicheln_6"]) == [
        "eicheln_6",
        "eicheln_ass",
        "rosen_6",
    ]


def test_diff_hands_finds_played_card():
    before = ["rosen_ass", "eicheln_6", "schellen_under"]
    diff = diff_hands(before, ["eicheln_6", "schellen_under"])
    assert diff.played == ["rosen_ass"] and diff.appeared == []
    assert diff_hands(before, ["eicheln_6", "schellen_ober"]).appeared == ["schellen_ober"]


def test_score_hand():
    s = score_hand({"a_1", "a_2", "x"}, {"a_1", "a_2", "a_3"})
    assert (s.tp, s.fp, s.fn, s.exact) == (2, 1, 1, False)
    assert score_hand({"a"}, {"a"}).exact


def test_stable_hand_votes_over_frames():
    a, b, c = (make_detection(i, 0.8, (0, 0, 10, 10)) for i in range(3))
    frames = [[a, b], [a, b, c], [a], [a, b]]  # c is a one-frame flicker, b is missed once
    assert stable_hand(frames) == sort_cards([a.label, b.label])
    assert stable_hand(frames[1:2]) == sort_cards([a.label, b.label, c.label])
    assert stable_hand([]) == []


def test_stable_hand_with_known_size_keeps_the_most_seen():
    a = make_detection(0, 0.9, (0, 0, 10, 10))
    b = make_detection(1, 0.3, (0, 0, 10, 10))
    c = make_detection(2, 0.8, (0, 0, 10, 10))
    frames = [[a, b], [a, c], [a, b]]
    assert stable_hand(frames, max_cards=2) == sort_cards([a.label, b.label])
    # same count: the more confident card wins
    assert stable_hand([[a, b], [a, c]], max_cards=2) == sort_cards([a.label, c.label])
    # two boxes of the same card in one frame count once
    assert stable_hand([[a, a], [c], [c]], max_cards=1) == [c.label]
