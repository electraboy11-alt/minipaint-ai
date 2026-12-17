"""Matching by meaning (meaning.py): only a clear match counts, never the whole-picture group,
and every group but that one says words the page's rules know (router.test.mjs checks those)."""

import meaning


def test_only_a_clear_match_counts_and_never_the_whole_picture_group():
    high, low = meaning.THRESHOLD + 0.03, meaning.THRESHOLD - 0.01
    assert meaning.pick([("kasli", high), ("zayif", high - 0.05)]) == "kasli"
    assert meaning.pick([("kasli", low), ("zayif", low - 0.05)]) is None  # not alike enough
    assert meaning.pick([("kasli", high), ("zayif", high - meaning.MARGIN / 2)]) is None  # two groups as alike
    assert meaning.pick([(meaning.NONE, high), ("kasli", high - 0.05)]) is None


def test_every_group_has_examples_and_all_but_the_whole_picture_one_say_something():
    routes = meaning.routes()
    assert meaning.NONE in routes and routes[meaning.NONE]["say"] is None
    for name, route in routes.items():
        assert len(route["examples"]) >= 4, name
        assert name == meaning.NONE or route["say"], name
