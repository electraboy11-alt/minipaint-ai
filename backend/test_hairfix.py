"""Saçı düzelt (hairfix.clean) on drawn pictures: no model."""

import pytest

import hairfix

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")


def _picture(halo: bool = True, speck: bool = True):
    """A grey wall, a dark round head of hair, a light line round it and a lone dark curl."""
    h, w = 120, 120
    rgb = np.full((h, w, 3), 120, np.uint8)
    rng = np.random.default_rng(1)
    rgb = np.clip(rgb.astype(np.int16) + rng.integers(-4, 5, rgb.shape), 0, 255).astype(np.uint8)
    hair = np.zeros((h, w), np.uint8)
    cv2.circle(hair, (60, 60), 30, 1, -1)
    if halo:
        cv2.circle(rgb, (60, 60), 32, (200, 200, 200), 2)
    rgb[hair > 0] = (25, 22, 20)
    if speck:
        cv2.circle(rgb, (100, 20), 3, (25, 22, 20), -1)
        cv2.circle(hair, (100, 20), 3, 1, -1)
    return rgb, hair.astype(bool)


def _ring(rgb):
    ring = np.zeros(rgb.shape[:2], np.uint8)
    cv2.circle(ring, (60, 60), 32, 1, 2)
    return ring > 0


def test_the_light_line_round_the_hair_and_a_lone_curl_are_taken_away():
    rgb, hair = _picture()
    out, report = hairfix.clean(rgb, hair, span=20.0)
    ring = _ring(rgb)
    # The halo is now about as light as the wall round it, the curl is gone.
    assert abs(float(out[ring].mean()) - 120) < abs(float(rgb[ring].mean()) - 120) / 3
    assert out[20, 100].mean() > 90
    assert report["halo"] > 0 and report["specks"] > 0
    # The hair itself stays dark.
    assert out[60, 60].mean() < 40


def test_what_is_kept_out_is_never_changed():
    rgb, hair = _picture()
    keep_out = np.zeros(hair.shape, bool)
    keep_out[85:, :] = True  # the face below the hair, its forehead as light as a halo
    out, _ = hairfix.clean(rgb, hair, span=20.0, keep_out=keep_out)
    assert (out[keep_out] == rgb[keep_out]).all()


def test_clean_hair_is_hardly_changed_and_says_so():
    rgb, hair = _picture(halo=False, speck=False)
    out, report = hairfix.clean(rgb, hair, span=20.0)
    assert report["halo"] == 0 and report["specks"] == 0
    # Only the one-pixel edge is softened; away from it nothing moves.
    assert (out[5, 5] == rgb[5, 5]).all() and (out[60, 60] == rgb[60, 60]).all()


def test_the_words_say_when_nothing_rough_was_found():
    assert "bulamadım" in hairfix.words({"specks": 0, "halo": 0, "edge": 40})
    said = hairfix.words({"specks": 12, "halo": 30, "edge": 40})
    assert "çizgi" in said and "parça" in said and "bulamadım" not in said
