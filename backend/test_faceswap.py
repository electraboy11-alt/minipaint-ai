"""Face swap without its models: fake sessions stand in for them."""

import io
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw

import faceswap
import fetch

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")


class Session:
    def __init__(self, output):
        self.output = output
        self.inputs = []

    def get_inputs(self):
        return [SimpleNamespace(name="input")]

    def run(self, _, feeds):
        self.inputs.append(feeds)
        return [self.output]


def face_at(x, y, size):
    """A face box with its five points where ArcFace's template puts them."""
    k = size / 112
    kps = [[x + px * k, y + py * k] for px, py in faceswap.TEMPLATE]
    return {"x": x, "y": y, "w": size, "h": size, "score": 0.9, "kps": kps}


@pytest.fixture
def models(monkeypatch):
    white = np.ones((1, 3, 128, 128), dtype=np.float32)  # the swapper draws a white face
    swapper, reader = Session(white), Session(np.ones((1, 512), dtype=np.float32))
    monkeypatch.setattr(faceswap, "_models", lambda: (swapper, reader, np.eye(512, dtype=np.float32)))
    monkeypatch.setattr(faceswap, "PASSES", 1)
    monkeypatch.setattr(faceswap, "_points_model", lambda: None)  # never downloaded in a test
    return swapper


def test_only_the_face_changes(models, monkeypatch):
    import faces

    photo = Image.new("RGB", (600, 400), (30, 90, 40))
    monkeypatch.setattr(faces, "find", lambda img: [face_at(250, 100, 112)] if img.size == photo.size else [face_at(10, 10, 60)])
    out, area = faceswap.swap(photo, Image.new("RGB", (100, 100)))
    # The middle of the face is the new (white) one, toned towards the photo's light.
    assert sum(out.getpixel((306, 170))) > sum(photo.getpixel((306, 170))) + 200
    for far in ((10, 10), (590, 390), (150, 156), (450, 156), (306, 350)):
        assert out.getpixel(far) == (30, 90, 40)
        assert area.getpixel(far) == 0
    assert area.getpixel((306, 170)) == 255
    # Swapped again on its own result, so less of the old face is left.
    monkeypatch.setattr(faceswap, "PASSES", 3)
    models.inputs.clear()
    faceswap.swap(photo, Image.new("RGB", (100, 100)))
    assert len(models.inputs) == 3


def test_the_face_named_by_where_it_is_is_changed(models, monkeypatch):
    import faces

    photo = Image.new("RGB", (900, 400), (30, 90, 40))
    # The biggest face is in the middle; the left and right ones are smaller.
    found = [face_at(400, 100, 112), face_at(60, 120, 90), face_at(720, 120, 90)]
    monkeypatch.setattr(faces, "find", lambda img: found)
    for place, inside, outside in (("right", 765, 456), ("left", 105, 456), ("", 456, 765), ("2", 456, 105)):
        _, area = faceswap.swap(photo, photo, None, False, place)
        assert area.getpixel((inside, 175)) == 255 and area.getpixel((outside, 175)) == 0, place
    with pytest.raises(faceswap.SwapError):
        faceswap.swap(photo, photo, None, False, "4")
    assert faceswap.pick(found, "middle", "")["x"] == 400


def test_a_big_face_is_drawn_bigger_and_every_face_with_everyone(models, monkeypatch):
    import faces

    photo = Image.new("RGB", (900, 400), (30, 90, 40))
    found = [face_at(100, 50, 300), face_at(600, 100, 90)]
    monkeypatch.setattr(faces, "find", lambda img: found if img.size == photo.size else [face_at(10, 10, 60)])
    enlarged = []

    def enlarge(img):
        enlarged.append(img.size)
        return img.resize((img.width * 4, img.height * 4))

    out, _ = faceswap.swap(photo, Image.new("RGB", (100, 100)), enlarge)
    assert enlarged == [(128, 128)]  # the big face only
    assert out.getpixel((650, 150)) == (30, 90, 40)  # the other face is left
    out, _ = faceswap.swap(photo, Image.new("RGB", (100, 100)), enlarge, everyone=True)
    assert sum(out.getpixel((650, 150))) > sum(photo.getpixel((650, 150))) + 200 and len(models.inputs) == 3


def test_no_face_is_said_plainly(models, monkeypatch):
    import faces

    monkeypatch.setattr(faces, "find", lambda img: [])
    with pytest.raises(faceswap.SwapError, match="yüz bulamadım"):
        faceswap.swap(Image.new("RGB", (50, 50)), Image.new("RGB", (50, 50)))


def test_a_download_with_the_wrong_checksum_is_not_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(faceswap, "DIR", str(tmp_path))
    monkeypatch.setattr(faceswap, "MODELS", {"swapper": ("s.onnx", "0" * 64, 3)})

    class Answer(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(fetch.urllib.request, "urlopen", lambda req, timeout: Answer(b"bad"))
    with pytest.raises(faceswap.SwapError, match="bozuk"):
        faceswap.download()
    assert list(tmp_path.iterdir()) == [] and faceswap.missing() == ["swapper"]


def test_a_broken_download_is_tried_again_carried_on_and_told_in_percent(tmp_path, monkeypatch):
    import hashlib

    data = bytes(range(256)) * 40  # 10240 bytes
    monkeypatch.setattr(faceswap, "DIR", str(tmp_path))
    monkeypatch.setattr(faceswap, "MODELS", {"swapper": ("s.onnx", hashlib.sha256(data).hexdigest(), len(data))})
    monkeypatch.setattr(fetch, "CHUNK", 1024)
    waits = []
    monkeypatch.setattr(fetch.time, "sleep", waits.append)
    asked = []

    class Answer(io.BytesIO):
        def __init__(self, body, status, cut=None):
            super().__init__(body)
            self.status, self.cut = status, cut

        def read(self, n=-1):
            if self.cut is not None and self.tell() >= self.cut:
                raise ConnectionResetError("cut")
            return super().read(n)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def urlopen(req, timeout):
        start = int((req.get_header("Range") or "bytes=0-")[6:-1])
        asked.append(start)
        if len(asked) == 1:
            return Answer(data, 200, cut=4096)  # the connection breaks after 4 KB
        if len(asked) == 2:
            raise TimeoutError("no answer")
        return Answer(data[start:], 206)

    monkeypatch.setattr(fetch.urllib.request, "urlopen", urlopen)
    notes = []
    faceswap.download(notes.append)
    assert (tmp_path / "s.onnx").read_bytes() == data and not (tmp_path / "s.onnx.part").exists()
    assert asked == [0, 4096, 4096]  # carried on from what was already here
    assert waits and waits[1] > waits[0]  # waited longer before each next try
    percents = [int(n.rsplit("%", 1)[1]) for n in notes if "%" in n]
    assert percents == sorted(percents) and percents[-1] == 100

    # Every try broken: said plainly, and the part kept for the next time.
    (tmp_path / "s.onnx").unlink()
    asked.clear()
    monkeypatch.setattr(fetch.urllib.request, "urlopen", lambda req, timeout: Answer(data, 200, cut=2048))
    with pytest.raises(faceswap.SwapError, match="indirilemedi"):
        faceswap.download()
    assert (tmp_path / "s.onnx.part").exists() and not (tmp_path / "s.onnx").exists()


def test_a_face_put_on_as_it_is_changes_only_the_face(monkeypatch):
    import faces

    photo = Image.new("RGB", (600, 400), (30, 90, 40))
    other = Image.new("RGB", (300, 300), (40, 40, 40))  # dark hair and background...
    other.paste((225, 170, 140), (60, 40, 240, 290))  # ...round a face's skin
    other.paste((60, 40, 30), (100, 110, 140, 125))  # brows
    other.paste((60, 40, 30), (160, 110, 200, 125))
    targets = {photo.size: [face_at(250, 100, 112)], other.size: [face_at(94, 60, 112)]}
    monkeypatch.setattr(faces, "find", lambda img: targets[img.size])
    out, area = faceswap.paste(photo, other)
    # The other face's brows come along (its colour and sharpness take the photo's: green, smooth).
    assert sum(out.getpixel((290, 157))) < sum((30, 90, 40)) - 15
    for far in ((10, 10), (590, 390), (150, 156), (450, 156), (306, 350)):
        assert out.getpixel(far) == (30, 90, 40) and area.getpixel(far) == 0


def test_a_face_turned_the_other_way_is_mirrored():
    kps = face_at(0, 0, 112)["kps"]
    kps[2][0] -= 20  # the nose to the picture's left: turned left
    mirrored = faceswap._mirror(kps, 112)
    assert faceswap.turn(kps) < 0 < faceswap.turn(mirrored)
    assert mirrored[0][0] < mirrored[1][0] and mirrored[3][0] < mirrored[4][0]  # still left eye, left mouth corner first


def test_a_sharp_face_on_a_blurry_photo_is_softened_and_on_a_sharp_one_kept():
    import cv2

    rng = np.random.default_rng(1)
    sharp = rng.integers(0, 255, (80, 80, 3), dtype=np.uint8)
    blurry = cv2.GaussianBlur(sharp, (0, 0), 3)
    mask = np.full((80, 80), 255, dtype=np.uint8)
    softened = faceswap._match_sharpness(sharp, blurry, mask)
    assert cv2.Laplacian(softened, cv2.CV_32F).var() < cv2.Laplacian(sharp, cv2.CV_32F).var() / 4
    assert faceswap._match_sharpness(sharp, sharp, mask) is sharp


def test_a_head_drawn_far_sharper_than_a_very_blurry_meme_can_be_softened_all_the_way():
    import cv2

    rng = np.random.default_rng(3)
    sharp = cv2.GaussianBlur(rng.integers(0, 255, (160, 160, 3), dtype=np.uint8), (0, 0), 1.0)
    blurry = cv2.GaussianBlur(sharp, (0, 0), 5)  # a drawn head on a small, smeared meme
    mask = np.full((160, 160), 255, dtype=np.uint8)

    def detail(a):
        return cv2.Laplacian(cv2.GaussianBlur(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), (0, 0), 1.0), cv2.CV_32F).var()

    softened = faceswap._match_sharpness(sharp, blurry, mask, 1.6, faceswap.SHRINK_STEPS_DEEP)
    assert detail(sharp) > 10 * detail(blurry)
    assert detail(softened) <= 1.6 * detail(blurry)


def test_a_face_is_bent_so_its_eyes_land_on_the_other_face_s_eyes():
    import cv2

    # The source: a white dot on each eye point; the target's eyes are wider apart.
    src = np.zeros((300, 300, 3), dtype=np.uint8)
    src_kps = face_at(90, 90, 112)["kps"]
    for x, y in src_kps[:2]:
        cv2.circle(src, (round(x), round(y)), 3, (255, 255, 255), -1)
    dst_kps = [list(p) for p in src_kps]
    dst_kps[0][0] -= 8
    dst_kps[1][0] += 8
    back = cv2.invertAffineTransform(faceswap._matrix(dst_kps, faceswap.SIZE))
    whole = np.vstack([back, [0, 0, 1]]) @ np.vstack([faceswap._matrix(src_kps, faceswap.SIZE), [0, 0, 1]])
    plain = cv2.warpAffine(src, whole[:2], (300, 300))
    bent = faceswap._bend(src, whole, src_kps, dst_kps, back, (300, 300))
    for x, y in dst_kps[:2]:
        assert bent[round(y), round(x)].sum() > plain[round(y), round(x)].sum()  # nearer the eye than without bending


def test_the_face_takes_the_photo_s_light_and_shadow_but_keeps_its_detail():
    face = np.full((100, 100, 3), 170, dtype=np.uint8)
    face[45:55, 20:80] = 60  # a detail: a dark line
    photo = np.full((100, 100, 3), 170, dtype=np.uint8)
    photo[:, :50] = 90  # the photo's face is in shadow on the left
    mask = np.full((100, 100), 255, dtype=np.uint8)
    lit = faceswap._relight(face, photo, mask, 100).astype(int)
    assert lit[20, 10].sum() < lit[20, 90].sum() - 60  # the shadow came along
    assert lit[50, 30].sum() < lit[20, 30].sum() - 60 and lit[50, 70].sum() < lit[20, 70].sum() - 60  # the line stayed


def test_a_head_comes_with_its_hair_and_what_is_left_of_the_old_one_is_redrawn(monkeypatch):
    import cv2
    import faces

    # The source: a head (hair, a face with a mouth) and a hand held beside it.
    src = np.full((400, 400, 3), 40, dtype=np.uint8)
    src_person = np.zeros((400, 400), dtype=np.uint8)
    cv2.ellipse(src_person, (156, 150), (55, 80), 0, 0, 360, 255, -1)
    cv2.ellipse(src, (156, 150), (55, 80), 0, 0, 360, (50, 35, 25), -1)  # hair
    cv2.ellipse(src, (156, 165), (45, 55), 0, 0, 360, (225, 170, 140), -1)  # face
    src[188:193, 135:177] = (90, 30, 30)  # mouth
    src_person[130:190, 245:285] = 255  # a hand
    src[130:190, 245:285] = (225, 170, 140)
    # The target: a bigger old head on a body, in a green room.
    photo = np.full((400, 600, 3), (30, 90, 40), dtype=np.uint8)
    person = np.zeros((400, 600), dtype=np.uint8)
    cv2.ellipse(person, (306, 150), (75, 105), 0, 0, 360, 255, -1)
    person[215:, 220:390] = 255
    photo[person > 0] = (200, 150, 120)
    source, target = Image.fromarray(src), Image.fromarray(photo)
    found = {source.size: [face_at(100, 100, 112)], target.size: [face_at(250, 100, 112)]}
    masks = {source.size: src_person, target.size: person}
    monkeypatch.setattr(faces, "find", lambda img: found[img.size])
    monkeypatch.setattr(faces, "person_mask", lambda img, grow=0: Image.fromarray(masks[img.size]))
    out, new, cleared, _ = faceswap.head(target, source)
    out = np.asarray(out).astype(int)
    assert out[190, 306].sum() < out[175, 306].sum() - 60  # the new face's mouth
    assert new.getpixel((306, 160)) > 200 and new.getpixel((306, 300)) == 0  # the head, not the body
    assert (out[150:190, 395:435] == (30, 90, 40)).all()  # no hand
    # The old head is cleared before the new one goes on: its hair beside the new head and
    # a beard under the chin are gone (filled from the room around).
    assert cleared.getpixel((238, 150)) == 255 and cleared.getpixel((306, 232)) == 255
    assert out[150, 238][1] > out[150, 238][0] + 20  # green, not the old skin
    assert (out[350:, :150] == (30, 90, 40)).all() and cleared.getpixel((50, 350)) == 0  # the room


def test_big_old_hair_and_ears_round_the_old_head_are_cleared_but_a_hand_and_the_shoulders_are_not(monkeypatch):
    import cv2
    import faces

    src = np.full((400, 400, 3), 40, dtype=np.uint8)
    src_person = np.zeros((400, 400), dtype=np.uint8)
    cv2.ellipse(src_person, (156, 150), (55, 80), 0, 0, 360, 255, -1)
    cv2.ellipse(src, (156, 150), (55, 80), 0, 0, 360, (225, 170, 140), -1)
    # The old head: big hair well past the head's room, ears, and a hand held up beside the
    # face, joined to the hair only by a thin finger; then the shoulders.
    photo = np.full((400, 600, 3), (30, 90, 40), dtype=np.uint8)
    person = np.zeros((400, 600), dtype=np.uint8)
    cv2.ellipse(person, (306, 135), (100, 75), 0, 0, 360, 255, -1)  # the hair
    cv2.ellipse(person, (306, 165), (60, 75), 0, 0, 360, 255, -1)  # the face
    person[150:185, 236:376] = 255  # the ears
    person[175:215, 400:440] = 255  # a hand
    person[170:176, 400:404] = 255
    person[245:, 200:420] = 255  # the shoulders
    photo[person > 0] = (200, 150, 120)
    source, target = Image.fromarray(src), Image.fromarray(photo)
    found = {source.size: [face_at(100, 100, 112)], target.size: [face_at(250, 100, 112)]}
    masks = {source.size: src_person, target.size: person}
    monkeypatch.setattr(faces, "find", lambda img: found[img.size])
    monkeypatch.setattr(faces, "person_mask", lambda img, grow=0: Image.fromarray(masks[img.size]))
    _, _, cleared, _ = faceswap.head(target, source)
    assert cleared.getpixel((218, 120)) == 255 and cleared.getpixel((394, 120)) == 255  # the hair's far sides
    assert cleared.getpixel((240, 168)) == 255  # an ear
    assert cleared.getpixel((425, 200)) == 0 and cleared.getpixel((306, 320)) == 0  # the hand, the shoulders


def test_the_neck_under_a_new_head_of_other_skin_is_toned_to_it_but_not_the_collar():
    S = faceswap.SIZE
    # In the head frame itself (the old head's matrix is the identity): a dark neck with a
    # white collar across it, under a light new face.
    photo = np.full((faceswap.HEAD, faceswap.HEAD, 3), (110, 70, 50), dtype=np.uint8)
    photo[S + 138:S + 144] = (245, 245, 245)  # the collar
    placed = np.full_like(photo, (220, 170, 140))
    face_mask = np.zeros(photo.shape[:2], np.uint8)
    face_mask[S + 20:S + 100, S + 30:S + 98] = 255
    person = np.full(photo.shape[:2], 255, np.uint8)
    out = faceswap._tone_neck(photo.astype(np.float32), photo, placed, face_mask, np.eye(3), person)
    toward = lambda img, y: np.abs(img[y, S + 64].astype(float) - placed[0, 0]).sum()
    assert toward(out, S + 122) < toward(photo, S + 122) - 60  # just under the chin: much nearer the new face
    assert toward(out, S + 122) < toward(out, S + 170) < toward(photo, S + 170)  # fading down the neck
    assert (out[S + 138:S + 144] == photo[S + 138:S + 144]).all()  # the collar is left
    assert (out[S + 190:] == photo[S + 190:]).all()  # below the band: as it was
    alike = np.full_like(photo, (112, 71, 51))  # a new face of the neck's own skin: nothing to tone
    assert (faceswap._tone_neck(photo.astype(np.float32), photo, alike, face_mask, np.eye(3), person) == photo).all()
    # A black high collar under the old face, no neck showing: it is not skin, left as it is
    # (it was taken for the neck and painted the new face's colour).
    covered = photo.copy()
    covered[S + 40:S + 100] = (180, 130, 105)  # the old face
    covered[S + 110:] = (12, 12, 14)  # the collar up to the chin
    out = faceswap._tone_neck(covered.astype(np.float32), covered, placed, face_mask, np.eye(3), person)
    assert (out == covered).all()


def test_a_side_the_photo_does_not_show_is_filled_from_the_other():
    import cv2

    # A face turned to the picture's right: its nose points there, and past its cheek on that
    # side is the dark room. The head it goes on looks to the front.
    image = np.full((300, 300, 3), 20, np.uint8)
    cv2.ellipse(image, (140, 160), (60, 80), 0, 0, 360, (200, 150, 120), -1)
    image[:, 190:] = 20
    points = [[110, 130], [165, 130], [170, 165], [118, 200], [160, 200]]
    front = [[110, 130], [170, 130], [140, 165], [115, 200], [165, 200]]
    out, filled = faceswap._fill_far_side(image.copy(), image, points, points, front)
    assert out[185, 195].astype(int).sum() > image[185, 195].astype(int).sum() + 150  # face, not room
    assert (out[150:220, 90:130] == image[150:220, 90:130]).all()  # the side it shows stays
    assert filled[185, 195] > 0.3 and filled[180, 100] == 0
    # Looking that way too, nothing is missing: nothing is filled.
    same, none = faceswap._fill_far_side(image.copy(), image, points, points, points)
    assert (same == image).all() and not none.any()


def test_the_new_head_keeps_the_pose_of_its_photo(monkeypatch):
    import faces

    # The face in the photo looks to the picture's right; the old head to its left. The head
    # is put on as its photo shows it, not mirrored to look the old head's way.
    turned = face_at(100, 100, 112)
    turned["kps"][2][0] += 25
    looks_left = face_at(250, 100, 112)
    looks_left["kps"][2][0] -= 25
    source, target = Image.new("RGB", (400, 400), (200, 150, 120)), Image.new("RGB", (600, 400), (200, 150, 120))
    monkeypatch.setattr(faces, "find", lambda img: [turned] if img.size == source.size else [looks_left])
    monkeypatch.setattr(faces, "person_mask", lambda img, grow=0: Image.new("L", img.size, 255))
    seen = []
    monkeypatch.setattr(faceswap, "_fill_far_side", lambda placed, image, points, landing, kps, most=None: (
        seen.append(faceswap.turn(landing)) or placed, np.zeros(placed.shape[:2], np.float32)))
    faceswap.head(target, source)
    assert seen and seen[0] > 0.1  # still looking right


def test_a_head_looking_the_other_way_or_turned_much_more_is_told_and_a_like_one_is_not(monkeypatch):
    import faces

    def looking(by):
        f = face_at(100, 100, 112)
        f["kps"][2][0] += by  # the nose off the eyes' middle: turned (see turn)
        return f

    source, target = Image.new("RGB", (400, 400)), Image.new("RGB", (600, 400))
    for src, old, told in ((25, -25, True), (25, 22, False), (0, 2, False), (0, 30, True)):
        monkeypatch.setattr(faces, "find", lambda img, s=src, o=old: [looking(s if img.size == source.size else o)])
        said = faceswap.head_pose_gap(target, source)
        assert (said is not None) == told, (src, old)
        if told:
            assert "Yüz değiştirme" in said  # the face swap, which keeps this photo's pose, is offered


def test_the_user_can_move_size_and_turn_the_new_head(monkeypatch):
    import faces

    source, target = Image.new("RGB", (400, 400), (200, 150, 120)), Image.new("RGB", (600, 400), (200, 150, 120))
    monkeypatch.setattr(faces, "find", lambda img: [face_at(100, 100, 112)] if img.size == source.size else [face_at(250, 100, 112)])
    monkeypatch.setattr(faces, "person_mask", lambda img, grow=0: Image.new("L", img.size, 255))

    def where(adjust=None):
        _, new, _, _ = faceswap.head(target, source, adjust=adjust)
        ys, xs = np.nonzero(np.asarray(new) > 127)
        return xs.mean(), ys.mean(), len(xs)

    x0, y0, n0 = where()
    x1, y1, _ = where({"x": 0.3})
    _, y2, _ = where({"y": 0.3})
    _, _, n3 = where({"scale": 1.3})
    assert x1 > x0 + 20 and abs(y1 - y0) < 3  # to the right
    assert y2 > y0 + 20  # down
    assert n3 > n0 * 1.4  # bigger
    _, _, n4 = where({"scale": 99})
    assert n4 < n0 * 1.6 ** 2 * 1.1  # kept within ADJUST


def test_a_head_to_draw_again_reaches_above_the_face_and_the_swapped_face_stays_below_the_brows(models, monkeypatch):
    import faces

    photo = Image.new("RGB", (600, 400), (30, 90, 40))
    face = face_at(250, 120, 112)
    monkeypatch.setattr(faces, "find", lambda img: [face] if img.size == photo.size else [face_at(10, 10, 60)])
    [(who, head, below, points, _, _)] = faceswap.heads(photo, Image.new("RGB", (100, 100)))
    assert points is None  # without the 68-point model
    assert who.shape == (512,) and abs(float(np.linalg.norm(who)) - 1) < 1e-5
    eyes_y, mouth_y = face["kps"][0][1], face["kps"][3][1]
    assert head.getpixel((306, round(eyes_y) - 70)) == 255  # the hair above the face is drawn again
    assert head.getpixel((306, round(mouth_y) + 15)) == 255  # and the chin
    assert head.getpixel((20, 20)) == 0 and head.getpixel((306, 395)) == 0
    assert below.getpixel((306, round(mouth_y))) == 255 and below.getpixel((306, round(eyes_y) - 40)) == 0
    # Faded out towards the head's edge, not cut there: no line where the swapped face ends.
    bottom = max(y for y in range(photo.height) if head.getpixel((306, y)) == 255)
    assert 0 < below.getpixel((306, bottom - 6)) < 255 and below.getpixel((306, bottom)) < 40
    # Put together: the swapped face below the brows, the drawn head (hair) above, and the
    # photo's own background round the drawn person.
    drawn, swapped = Image.new("RGB", photo.size, (90, 60, 30)), Image.new("RGB", photo.size, (220, 180, 150))
    person = Image.new("L", photo.size, 0)
    person.paste(255, (296, 0, 316, 400))  # a narrow head: the oval's sides are background
    monkeypatch.setattr(faces, "person_mask", lambda img, grow=0: person if img is drawn else Image.new("L", img.size, 0))
    out = faceswap.settle_heads(drawn, swapped, Image.new("L", photo.size, 255), photo, [faceswap.Head(who, head, below, None)])

    def near(xy, colour):
        return sum(abs(a - b) for a, b in zip(out.getpixel(xy), colour)) < 40

    assert near((306, round(mouth_y)), (220, 180, 150))
    assert near((306, round(eyes_y) - 60), (90, 60, 30))
    side = next(x for x in range(150, 300) if head.getpixel((x, round(eyes_y))) == 255)
    assert near(((side + 296) // 2, round(eyes_y)), (30, 90, 40))


def test_a_talking_mouth_that_comes_out_closed_is_noticed_and_a_still_one_is_not():
    def face(gap):
        p = np.zeros((68, 2))
        p[48], p[54] = (110, 160), (150, 160)  # the mouth's corners, 40 apart
        p[62], p[66] = (130, 158), (130, 158 + gap)
        return p

    assert faceswap.mouth_closed(face(14), face(2))  # talking in the photo, shut after
    assert not faceswap.mouth_closed(face(14), face(10))  # still open
    assert not faceswap.mouth_closed(face(1), face(0))  # it was closed already
    assert not faceswap.mouth_closed(face(14), None)  # the new face not found: nothing said


def test_a_talking_turned_face_is_told_so_and_a_still_one_is_not():
    def face(mouth_gap, nose_x, right_eye_y=100):
        p = np.zeros((68, 2))
        p[36], p[45] = (100, 100), (160, right_eye_y)  # the eyes' outer corners
        p[30] = (nose_x, 130)  # the nose tip
        p[48], p[54] = (110, 160), (150, 160)  # the mouth's corners
        p[62], p[66] = (130, 158), (130, 158 + mouth_gap)  # the inner lips
        return p

    assert faceswap.expression(face(0, 130)) == ""
    said = faceswap.expression(face(14, 150, 130))
    assert "mouth open" in said and "turned" in said and "tilted" in said


def test_a_drawn_face_takes_the_old_face_s_warmth_and_its_lit_side():
    import cv2

    size = (200, 200)
    # The outline (jaw and brows, the first 27 points) round the middle; the rest inside.
    ring = np.array([(100 + 60 * np.cos(t), 100 + 60 * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 27, endpoint=False)]
                    + [(100, 100)] * 41)
    ring[36], ring[45] = (75, 90), (125, 90)  # the eyes' outer corners
    old = np.zeros((200, 200, 3), dtype=np.uint8)
    old[:, :100], old[:, 100:] = (235, 165, 125), (170, 110, 80)  # warm skin, lit from the left
    new = np.full((200, 200, 3), (215, 190, 180), dtype=np.uint8)  # pale, evenly lit
    area = Image.new("L", size, 0)
    area.paste(255, (20, 20, 180, 180))
    out = faceswap._tone(new, old, faceswap.Head(None, area, area, ring), ring).astype(np.uint8)
    lab = lambda rgb: cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2LAB).astype(float)
    assert lab(out)[100, 90:110, 1].mean() > lab(new)[100, 90:110, 1].mean() + 3  # warmer (redder)
    assert lab(out)[100, 60:80, 0].mean() > lab(out)[100, 120:140, 0].mean() + 5  # the left side lit
    assert (out[5, 5] == new[5, 5]).all()  # outside the head nothing changes


def test_the_light_drawn_on_a_cheek_is_toned_with_the_skin_round_it():
    """The model draws a bright, nearly white light on a cheek: too white for the skin test,
    it was not toned and stayed pale in the darker, warmer face, a patch under the eye."""
    import cv2

    ring = np.array([(100 + 60 * np.cos(t), 100 + 60 * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 27, endpoint=False)]
                    + [(100, 100)] * 41)
    ring[36], ring[45] = (75, 90), (125, 90)
    old = np.full((200, 200, 3), (170, 110, 80), dtype=np.uint8)  # darker, warm skin in the meme's light
    new = np.full((200, 200, 3), (215, 190, 180), dtype=np.uint8)
    new[120:140, 60:80] = (250, 248, 246)  # the light on the cheek
    new[30:45, 85:115] = (40, 30, 25)  # a dark fringe over the forehead
    area = Image.new("L", (200, 200), 0)
    area.paste(255, (20, 20, 180, 180))
    out = faceswap._tone(new, old, faceswap.Head(None, area, area, ring), ring).astype(np.uint8)
    lab = lambda rgb: cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2LAB).astype(float)
    skin = lab(new)[100, 130, 0] - lab(out)[100, 130, 0]  # how much darker the skin was made
    shine = lab(new)[130, 70, 0] - lab(out)[130, 70, 0]
    assert skin > 10 and shine > skin / 2  # the light darkened with it, not left a pale patch
    assert lab(out)[130, 70, 1] > lab(new)[130, 70, 1] + 3  # and as warm
    assert abs(lab(out)[37, 100, 0] - lab(new)[37, 100, 0]) < skin / 2  # the dark fringe: not as skin


def test_the_shadow_round_an_eye_takes_less_of_the_skin_s_colour_than_the_lit_skin():
    """The old face's warm colour moved the same on every pixel: on the dark round the eyes
    (still skin to the skin test) it became a red-brown rim. A light's colour shows less on a
    shadow; the lit skin is warmed all the same."""
    import cv2

    ring = np.array([(100 + 60 * np.cos(t), 100 + 60 * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 27, endpoint=False)]
                    + [(100, 100)] * 41)
    ring[36], ring[45] = (75, 90), (125, 90)
    old = np.full((200, 200, 3), (235, 165, 125), dtype=np.uint8)  # warm skin in the meme's light
    new = np.full((200, 200, 3), (215, 190, 180), dtype=np.uint8)  # pale
    new[80:95, 65:90] = (70, 52, 46)  # the shadow round an eye
    area = Image.new("L", (200, 200), 0)
    area.paste(255, (20, 20, 180, 180))
    out = faceswap._tone(new, old, faceswap.Head(None, area, area, ring), ring).astype(np.uint8)
    lab = lambda rgb: cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2LAB).astype(float)
    warmer = lambda y, x: np.linalg.norm(lab(out)[y, x, 1:] - lab(new)[y, x, 1:])
    assert warmer(130, 130) > 4  # the lit skin takes the old face's warmth
    assert warmer(87, 77) < warmer(130, 130) / 2  # the shadow much less: no red-brown rim


def test_the_chin_below_the_head_s_area_is_toned_with_the_rest_of_the_face():
    """The head's area stops above the old chin (CHIN_ROOM); the new face's chin under it
    was left in its old colour, a pale band under the toned cheeks."""
    import cv2

    ring = np.array([(100 + 60 * np.cos(t), 100 + 60 * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 27, endpoint=False)]
                    + [(100, 100)] * 41)
    ring[36], ring[45] = (75, 90), (125, 90)
    old = np.full((200, 200, 3), (235, 165, 125), dtype=np.uint8)  # warm skin
    new = np.full((200, 200, 3), (215, 190, 180), dtype=np.uint8)  # pale
    area = Image.new("L", (200, 200), 0)
    area.paste(255, (20, 20, 180, 130))  # stops well above the chin (y 160)
    out = faceswap._tone(new, old, faceswap.Head(None, area, area, ring), ring).astype(np.uint8)
    a = cv2.cvtColor(out, cv2.COLOR_RGB2LAB).astype(float)[..., 1]
    cheek, chin = a[100, 70:90].mean(), a[145:150, 95:105].mean()
    assert chin > a[0, 0] + 3 and abs(chin - cheek) < 2  # toned like the cheeks, not left pale
    assert (out[195, 100] == new[195, 100]).all()  # below the face (the neck, the collar) nothing changes


def test_the_new_face_gets_the_texture_of_the_person_s_own_skin_but_not_on_the_eyes():
    import cv2

    def layout(size):  # 68 points: the outline round the middle, the features inside it
        c = size / 2
        p = np.array([(c + 0.4 * size * np.cos(t), c + 0.4 * size * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 27, endpoint=False)]
                     + [(c, c)] * 41)
        p[27:36] = [(c + dx, c + dy) for dx, dy in zip(np.linspace(-3, 3, 9), np.linspace(-6, 6, 9))]  # the nose
        p[36:42] = [(c - 0.15 * size + dx, c - 0.12 * size) for dx in np.linspace(-6, 6, 6)]  # the eyes
        p[42:48] = [(c + 0.15 * size + dx, c - 0.12 * size) for dx in np.linspace(-6, 6, 6)]
        p[48:68] = [(c + dx, c + 0.2 * size) for dx in np.linspace(-8, 8, 20)]  # the mouth
        return p

    rng = np.random.default_rng(1)
    own = np.clip(np.full((400, 400, 3), (200, 150, 120), dtype=np.float32) + rng.normal(0, 12, (400, 400, 1)), 0, 255).astype(np.uint8)
    new = np.full((200, 200, 3), (210, 160, 130), dtype=np.uint8)  # smooth as plastic
    area = Image.new("L", (200, 200), 255)
    head = faceswap.Head(None, area, area, None, (own, layout(400)))
    points = layout(200)
    out = faceswap._texture(new, head, points)
    grey = lambda rgb: cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2LAB)[..., 0].astype(float)
    cheek = grey(out)[120:140, 50:70]
    assert cheek.std() > grey(new)[120:140, 50:70].std() + 1  # skin texture on the cheek
    eye = (round(points[38][0]), round(points[38][1]))
    assert (out[eye[1], eye[0]] == new[eye[1], eye[0]]).all() and (out[2, 2] == new[2, 2]).all()
    # A shadow at the edge of the cheek in their photo is not tiled across the new face (a
    # user's photo: a row of dots over both cheeks).
    shaded = own.copy()
    jaw, nose = layout(400)[3], layout(400)[31]
    half = int(np.linalg.norm(jaw - nose) * 0.3)
    cx, cy = (jaw + nose) / 2
    y0, x0 = int(cy) - half, int(cx) - half
    cv2.circle(shaded, (x0 + 4, y0 + 2 * half - 4), half // 3, (60, 40, 30), -1)
    plain = grey(faceswap._texture(new, head, points))
    dotted = grey(faceswap._texture(new, faceswap.Head(None, area, area, None, (shaded, layout(400))), points))
    assert np.abs(dotted - plain).max() < 3


def test_a_hand_in_front_of_the_face_is_found_but_not_the_lips_nor_a_face_not_changed(monkeypatch):
    import cv2

    import faces

    photo = Image.new("RGB", (400, 400), (200, 150, 120))
    face = face_at(100, 100, 200)
    monkeypatch.setattr(faces, "find", lambda img: [face])
    m = faceswap._matrix(face["kps"], faceswap.OCCLUSION_SIZE)
    back = cv2.invertAffineTransform(m)
    to_photo = lambda x, y: tuple(round(v) for v in cv2.transform(np.float32([[[x, y]]]), back)[0, 0])
    mouth = cv2.transform(np.float32(face["kps"])[3:5][None], m)[0].mean(axis=0)

    def xseg(*holes):  # 1: face; 0 (a hole): something else in front of it
        is_face = np.ones((1, faceswap.OCCLUSION_SIZE, faceswap.OCCLUSION_SIZE, 1), dtype=np.float32)
        for x0, y0, x1, y1 in holes:
            is_face[0, y0:y1, x0:x1] = 0
        monkeypatch.setattr(faceswap, "_occlusion_model", lambda: Session(is_face))

    everywhere = Image.new("L", photo.size, 255)
    xseg((110, 110, 170, 190))  # a hand over the cheek and the nose
    front = faceswap.occluders(photo, everywhere)
    assert front.getpixel(to_photo(140, 150)) == 255
    assert front.getpixel(to_photo(60, 80)) == 0 and front.getpixel((5, 5)) == 0
    # The lips alone (XSeg leaves them out in a beard) are not in front of the face.
    mx, my = round(mouth[0]), round(mouth[1])
    xseg((mx - 30, my - 12, mx + 30, my + 12))
    assert faceswap.occluders(photo, everywhere) is None
    # A face that is not changed is not looked at, and LOCAL_OCCLUSION=0 turns it off.
    xseg((110, 110, 170, 190))
    assert faceswap.occluders(photo, Image.new("L", photo.size, 0)) is None
    monkeypatch.setenv("LOCAL_OCCLUSION", "0")
    assert faceswap.occluders(photo, everywhere) is None


def test_more_photos_of_the_person_are_averaged_into_the_identity_but_not_someone_else(monkeypatch):
    import faces

    def unit(*v):
        v = np.array(v + (0.0,) * (512 - len(v)), dtype=np.float32)
        return v / np.linalg.norm(v)

    ids = {10: unit(1, 0.4), 20: unit(1, -0.4), 30: unit(0, 0, 1)}  # by the photo's colour
    monkeypatch.setattr(faceswap, "face_id", lambda rgb, kps: ids[int(rgb[0, 0, 0])])
    monkeypatch.setattr(faces, "find", lambda img: [] if img.getpixel((0, 0))[0] == 40 else [face_at(0, 0, 50)])
    photo = lambda c: Image.new("RGB", (60, 60), (c, c, c))
    own = faceswap.who(photo(10), face_at(0, 0, 50))
    both = faceswap.who(photo(10), face_at(0, 0, 50), [photo(20), photo(30), photo(40)])
    # The same person's other photo pulls the identity to the middle; someone else and a
    # photo with no face change nothing.
    assert float(both @ unit(1, 0)) > float(own @ unit(1, 0)) + 0.05
    assert abs(float(both @ unit(0, 0, 1))) < 1e-6 and abs(float(np.linalg.norm(both)) - 1) < 1e-5


def test_a_small_dark_or_turned_face_photo_is_told_but_a_good_one_is_not(monkeypatch):
    import faces

    def face(x, y, size, turned=0.0):
        f = face_at(x, y, size)
        f["kps"][2][0] += turned * size * 0.3
        return f

    target = Image.new("RGB", (300, 300), (150, 120, 100))
    for source, found, expect in (
            (Image.new("RGB", (310, 300), (200, 160, 140)), face(50, 50, 200), 0),
            (Image.new("RGB", (310, 300), (200, 160, 140)), face(50, 50, 60), 1),  # small
            (Image.new("RGB", (310, 300), (30, 25, 20)), face(50, 50, 200), 1),  # dark
            (Image.new("RGB", (310, 300), (200, 160, 140)), face(50, 50, 200, turned=1.0), 1),
            # half turned: one cheek hidden, though not yet near profile (where the jaw isn't measured)
            (Image.new("RGB", (310, 300), (200, 160, 140)), face(50, 50, 200, turned=0.5), 1)):
        monkeypatch.setattr(faces, "find", lambda img, f=found: [f] if img.size == (310, 300) else [face(50, 50, 200)])
        assert len(faceswap.advise(target, source)) == expect


def test_glasses_are_found_where_the_face_parser_sees_them_and_a_speck_is_not_glasses(monkeypatch):
    import cv2

    import faces

    photo = Image.new("RGB", (400, 400), (200, 150, 120))
    face = face_at(100, 100, 200)
    monkeypatch.setattr(faces, "find", lambda img: [face])
    size = faceswap.PARSING_SIZE
    m, _ = cv2.estimateAffinePartial2D(np.float32(face["kps"]), np.float32(faceswap.FFHQ) * size)
    to_photo = lambda x, y: tuple(round(v) for v in cv2.transform(np.float32([[[x, y]]]), cv2.invertAffineTransform(m))[0, 0])

    def parser(*boxes):  # skin everywhere, glasses in the boxes
        parts = np.zeros((1, 19, size, size), dtype=np.float32)
        parts[0, 1] = 1
        for x0, y0, x1, y1 in boxes:
            parts[0, faceswap.GLASSES_LABEL, y0:y1, x0:x1] = 2
        monkeypatch.setattr(faceswap, "_parsing_model", lambda: Session(parts))

    parser((170, 225, 350, 260))  # across the eyes
    lenses = faceswap.glasses(photo)
    assert lenses.getpixel(to_photo(260, 242)) == 255 and lenses.getpixel(to_photo(260, 400)) == 0
    parser((250, 240, 256, 246))
    assert faceswap.glasses(photo) is None


def test_hair_from_another_photo_lands_above_the_new_face_lit_as_this_photo_and_off_the_face(monkeypatch):
    import cv2

    import faces

    size = faceswap.PARSING_SIZE
    parts = np.zeros((1, 19, size, size), dtype=np.float32)
    parts[0, faceswap.SKIN_LABEL] = 1
    parts[0, faceswap.HAIR_LABEL, 60:300, 150:360] = 2  # over the head, down into the face
    monkeypatch.setattr(faceswap, "_parsing_model", lambda: Session(parts))
    source = Image.new("RGB", (400, 400), (200, 160, 140))  # a bright selfie
    photo = Image.new("RGB", (600, 400), (60, 50, 40))  # a dark meme
    src_face, old_face = face_at(100, 100, 200), face_at(250, 120, 112)
    monkeypatch.setattr(faces, "find", lambda img: [src_face] if img.size == source.size else [old_face])
    m, _ = cv2.estimateAffinePartial2D(np.float32(old_face["kps"]), np.float32(faceswap.FFHQ) * size)
    at = lambda x, y: tuple(round(v) for v in cv2.transform(np.float32([[[x, y]]]), cv2.invertAffineTransform(m))[0, 0])

    hair = faceswap.hair_in(source)
    assert hair is not None
    k = np.array(old_face["kps"])
    points = np.array([[x, y] for x in (k[0][0] - 5, k[1][0] + 5) for y in (k[0][1] - 5, k[3][1] + 5)])  # the old face
    area = Image.new("L", photo.size, 0)
    area.paste(255, (240, 140, 370, 260))
    head = faceswap.Head(None, area, Image.new("L", photo.size, 0), points)
    out, grown, keep = faceswap.put_hair(photo, photo, hair, head)

    top, edge = at(255, 150), at(255, 61)  # in the hair; at its very edge
    face = tuple(round(v) for v in k[2])
    assert out.getpixel(top) != photo.getpixel(top)  # the hair is put on
    assert sum(out.getpixel(top)) < sum(source.getpixel((0, 0)))  # darker, lit as the meme
    assert out.getpixel(face) == photo.getpixel(face)  # not over the face: that is the swap's
    assert grown.area.getpixel(edge) == 255 and area.getpixel(edge) == 0  # the head takes in all the hair
    assert keep.getpixel(top) == 255 and keep.getpixel(edge) == 0  # its edge is left to the model

    # Beside the face, where the new hair does not reach, the old head lighter than the face
    # (a bright wall seen by the ear) is given the hair's colour before the model draws there:
    # left, it came out as a white blotch ringed by the new hair. Darker (old hair) is left.
    walled = photo.copy()
    walled.paste((235, 235, 235), (242, 200, 262, 220))
    walled.paste((20, 15, 10), (242, 222, 262, 240))
    out, _, keep = faceswap.put_hair(walled, walled, hair, head)
    assert keep.getpixel((252, 210)) == 0 and keep.getpixel((252, 231)) == 0  # no hair of the photo there
    assert sum(out.getpixel((252, 210))) < sum(walled.getpixel((252, 210))) - 150
    assert out.getpixel((252, 233)) == walled.getpixel((252, 233))  # the dark old hair: as it was
    eared = photo.copy()
    eared.paste((240, 190, 160), (242, 200, 262, 220))  # a lit ear, lighter than the face: skin
    out, _, _ = faceswap.put_hair(eared, eared, hair, head)
    assert out.getpixel((252, 210)) == eared.getpixel((252, 210))  # left (was painted hair colour)
    assert out.getpixel(face) == photo.getpixel(face)  # the face itself untouched

    parts[0, faceswap.HAIR_LABEL] = 0  # a bald head: no hair to take
    assert faceswap.hair_in(source) is None


def test_the_photos_own_hair_is_kept_and_the_head_is_cut_to_the_face_and_that_hair(monkeypatch):
    import faces

    photo = Image.new("RGB", (600, 400), (60, 50, 40))
    old_face = face_at(250, 120, 112)
    monkeypatch.setattr(faces, "find", lambda img: [old_face])
    k = np.array(old_face["kps"])
    hair = np.zeros((400, 600), bool)
    hair[60:int(k[0][1]) - 10, 230:380] = True  # above the eyes, over the head
    monkeypatch.setattr(faceswap, "_part_in_photo", lambda rgb, kps, label: hair.copy() if label == faceswap.HAIR_LABEL else None)
    points = np.array([[x, y] for x in (k[0][0] - 5, k[1][0] + 5) for y in (k[0][1] - 5, k[3][1] + 5)])
    area = Image.new("L", photo.size, 0)
    area.paste(255, (150, 20, 460, 330))  # the oval's room round the head
    head = faceswap.Head(None, area, Image.new("L", photo.size, 0), points)
    got = faceswap.keep_photo_hair(photo, head)
    assert got is not None
    cut, keep, _ = got
    cut_area, keep = np.asarray(cut.area) > 127, np.asarray(keep) > 127
    assert keep[80, 300] and not keep[61, 300]  # the hair kept, its edge left to the model
    face = tuple(round(v) for v in k[2])
    assert cut_area[face[1], face[0]] and not keep[face[1], face[0]]  # the face is drawn
    assert not cut_area[25, 160] and (np.asarray(area) > 127)[25, 160]  # the oval's room round it: not
    assert not (cut_area & ~(np.asarray(area) > 127)).any()  # only smaller

    hair[:] = False  # no hair found (bald, or no parsing model): drawn as usual
    assert faceswap.keep_photo_hair(photo, head) is None


def test_with_the_photos_hair_kept_its_forehead_and_brows_stay_the_photos_but_just_above_the_eyes(monkeypatch):
    import faces

    photo = Image.new("RGB", (600, 400), (60, 50, 40))
    old_face = face_at(250, 120, 112)
    monkeypatch.setattr(faces, "find", lambda img: [old_face])
    k = np.array(old_face["kps"])
    span = float(np.linalg.norm(k[1] - k[0]))
    eyes_y = int(k[0][1])
    hair = np.zeros((400, 600), bool)
    hair[20:eyes_y - round(span), 230:380] = True  # a high forehead: the hair ends an eye distance above the eyes
    monkeypatch.setattr(faceswap, "_part_in_photo", lambda rgb, kps, label: hair.copy() if label == faceswap.HAIR_LABEL else None)
    points = np.array([[x, y] for x in (k[0][0] - 5, k[1][0] + 5) for y in (eyes_y - 5, k[3][1] + 5)])
    area = Image.new("L", photo.size, 0)
    area.paste(255, (150, 10, 460, 330))
    cut, keep, forehead = faceswap.keep_photo_hair(photo, faceswap.Head(None, area, Image.new("L", photo.size, 0), points))
    assert (np.asarray(forehead) > 127)[eyes_y - round(span * 0.65), round((k[0][0] + k[1][0]) / 2)]
    cut, keep = np.asarray(cut.area) > 127, np.asarray(keep) > 127
    middle = round((k[0][0] + k[1][0]) / 2)
    high, brow, low = eyes_y - round(span * 0.65), eyes_y - round(span * 0.3), eyes_y - round(span * 0.08)
    assert keep[high, middle] and cut[high, middle]  # the forehead: the photo's, kept in the head (its colour stays)
    assert not cut[25, 160]  # the oval's room beside the face: not
    assert keep[brow, middle]  # the brows: the photo's (drawn, they got the person's fringe over them)
    assert cut[low, middle] and not keep[low, middle]  # just above the eyes: drawn, the face meets it
    assert not keep[k[2][1].round().astype(int), middle]  # the face itself: drawn


def test_the_kept_forehead_takes_the_new_faces_colour_and_nothing_else_changes():
    photo = Image.new("RGB", (200, 200), (200, 200, 200))
    photo.paste((150, 110, 95), (60, 30, 140, 80))  # the old forehead, a paler, pinker skin
    photo.paste((30, 25, 20), (60, 10, 140, 30))  # the hair
    photo.paste((120, 80, 55), (60, 90, 140, 170))  # the new face below it, darker and warmer
    below = Image.new("L", photo.size, 0)
    below.paste(255, (60, 90, 140, 170))
    forehead = Image.new("L", photo.size, 0)
    forehead.paste(255, (60, 30, 140, 80))
    head = faceswap.Head(None, below, below, None)
    out = faceswap.forehead_as_face(photo, head, forehead)
    import cv2
    lab = lambda img, xy: cv2.cvtColor(np.uint8([[img.getpixel(xy)]]), cv2.COLOR_RGB2LAB)[0, 0].astype(int)
    face, before, after = lab(photo, (100, 130)), lab(photo, (100, 55)), lab(out, (100, 55))
    assert np.abs(after - face).sum() < np.abs(before - face).sum() / 3  # the forehead: as the face now
    assert out.getpixel((100, 20)) == photo.getpixel((100, 20))  # the hair: as it was
    assert out.getpixel((100, 130)) == photo.getpixel((100, 130))  # the face itself: as it was
    assert out.getpixel((10, 190)) == photo.getpixel((10, 190))  # the rest: as it was


def test_a_beard_is_found_round_the_mouth_but_a_shadow_or_a_dark_shirt_under_a_bare_chin_is_not(monkeypatch):
    import cv2
    import faces

    old_face = face_at(200, 100, 160)
    monkeypatch.setattr(faces, "find", lambda img: [old_face])
    k = np.array(old_face["kps"])
    mouth = ((k[3] + k[4]) / 2).round().astype(int)
    span = float(np.linalg.norm(k[1] - k[0]))
    bare = Image.new("RGB", (560, 520), (200, 160, 140))  # skin
    lips = (mouth[0] - 15, mouth[1] - 5, mouth[0] + 15, mouth[1] + 5)
    bare.paste((190, 90, 90), lips)
    shirt = bare.copy()
    shirt.paste((20, 20, 20), (0, mouth[1] + round(span * 1.2), 560, 520))  # a dark shirt well under the chin
    assert faceswap.beard(shirt) is None  # the chin is skin: no beard
    bearded = bare.copy()
    a = np.asarray(bearded).copy()
    cv2.ellipse(a, (int(mouth[0]), int(mouth[1]) + 15), (int(span * 0.8), int(span * 0.6)), 0, 0, 360, (45, 35, 30), -1)
    a[lips[1]:lips[3], lips[0]:lips[2]] = (190, 90, 90)  # the lips, in the beard
    got = faceswap.beard(Image.fromarray(a))
    assert got is not None
    got = np.asarray(got) > 127
    assert got[mouth[1] + 30, mouth[0]]  # the chin: beard
    assert not got[mouth[1], mouth[0]]  # the lips: not
    assert not got[int(k[0][1]), int(k[0][0])]  # the eye: not


def test_hair_of_a_turned_selfie_lands_over_the_face_middle_and_a_strand_down_the_neck_is_left(monkeypatch):
    import faces

    source = Image.new("RGB", (400, 400), (90, 70, 60))
    src_face = face_at(100, 100, 200)
    k = np.array(src_face["kps"])
    eyes, mouth = (k[0] + k[1]) / 2, (k[3] + k[4]) / 2
    hair = np.zeros((400, 400), bool)
    hair[60:int(eyes[1]) - 20, int(eyes[0]) - 20:int(eyes[0]) + 140] = True  # the hair off to one side: a turned head
    strand = (int(mouth[1]) + 40, int(eyes[0]) + 100)
    hair[int(eyes[1]) - 20:strand[0] + 20, strand[1] - 5:strand[1] + 5] = True  # down past the mouth, joined to it
    monkeypatch.setattr(faceswap, "_part_in_photo", lambda rgb, kps, label: hair.copy() if label == faceswap.HAIR_LABEL else None)
    photo = Image.new("RGB", (600, 500), (60, 50, 40))
    old_face = face_at(250, 150, 112)
    monkeypatch.setattr(faces, "find", lambda img: [src_face] if img.size == source.size else [old_face])

    got = faceswap.hair_in(source)
    assert got is not None and not got[1][strand]  # short hair: not down the neck
    assert faceswap.hair_in(source, long=True)[1][strand]  # long hair may be
    area = Image.new("L", photo.size, 0)
    area.paste(255, (200, 60, 420, 300))
    out, _, _ = faceswap.put_hair(photo, photo, got, faceswap.Head(None, area, area, None))
    put = np.nonzero(np.any(np.asarray(out) != np.asarray(photo), axis=2))
    t = np.array(old_face["kps"])
    middle = ((t[0] + t[1]) / 2)[0]
    assert abs(np.median(put[1]) - middle) < 0.15 * (t[1][0] - t[0][0]) * 4  # over the face, not off to its side
    assert put[0].max() < ((t[3] + t[4]) / 2)[1]  # nothing below the mouth


def test_short_hair_is_drawn_near_the_old_head_long_hair_in_the_whole_oval(models, monkeypatch):
    import faces

    photo = Image.new("RGB", (600, 400), (30, 90, 40))
    face = face_at(250, 120, 112)
    monkeypatch.setattr(faces, "find", lambda img: [face] if img.size == photo.size else [face_at(10, 10, 60)])
    old_head = Image.new("L", photo.size, 0)
    old_head.paste(255, (290, 100, 322, 400))  # a narrow head and body: the oval's sides are background
    monkeypatch.setattr(faces, "person_mask", lambda img, grow=0: old_head)
    eyes_y = round(face["kps"][0][1])
    [short] = faceswap.heads(photo, Image.new("RGB", (100, 100)))
    [long] = faceswap.heads(photo, Image.new("RGB", (100, 100)), hair_room=None)
    side = next(x for x in range(150, 300) if long.area.getpixel((x, eyes_y)) == 255)
    assert short.area.getpixel((side, eyes_y)) == 0  # far past the old head: not drawn for short hair
    assert short.area.getpixel((306, eyes_y)) == 255  # the face itself still is


def _face_points(width, depth, x0=100.0, y0=100.0, far=1.0):
    """68 points of a face: the jaw (0..16) half an ellipse from ear to ear `depth` below them,
    eyes above, the mouth below the eyes. far: how narrow its right side shows (a turn)."""
    cx = x0 + width / 2
    angles = np.linspace(np.pi, 0, 17)
    jaw = np.stack([cx + width / 2 * np.cos(angles), y0 + depth * np.sin(angles)], axis=1)
    p = np.tile([cx, y0 - 20], (68, 1)).astype(np.float64)
    p[:17] = jaw
    p[27:31] = [[cx, y0 - 12 + 4 * k] for k in range(4)]
    p[36:42] = [cx - width * 0.25, y0 - 15]
    p[42:48] = [cx + width * 0.25, y0 - 15]
    p[48:68] = [cx, y0 + 15]
    p[:, 0] = np.where(p[:, 0] > cx, cx + (p[:, 0] - cx) * far, p[:, 0])
    return p


def test_the_jaw_drawn_moves_toward_the_persons_own_also_from_a_photo_turned_sideways():
    old = _face_points(100, 40)  # a round old face
    own = _face_points(50, 60, 400, 50)  # the person's: smaller photo, chin further below the mouth
    facing = [[0, 0], [10, 0], [5, 3], [2, 8], [8, 8]]
    guide = faceswap.jaw_guide(old, own, facing, facing)
    assert guide[8][1] > old[8][1]  # the chin lower, as the person's is
    assert np.abs(guide - old).max() <= faceswap.JAW_MOVE * 100 + 1e-6  # but not far
    assert np.allclose(guide[[0, 1, 15, 16]], old[[0, 1, 15, 16]]) and np.allclose(guide[17:], old[17:])
    # The same person turned: their right side squeezed. The side facing the camera is their
    # shape, so the jaw drawn is the same.
    turned = [[0, 0], [10, 0], [8, 3], [2, 8], [8, 8]]
    from_turned = faceswap.jaw_guide(old, _face_points(50, 60, 400, 50, far=0.5), facing, turned)
    assert np.allclose(from_turned, guide, atol=0.5)
    profile = [[0, 0], [10, 0], [13, 3], [2, 8], [8, 8]]
    assert faceswap.jaw_guide(old, own, facing, profile) is None
    # A person with a shorter, slimmer jaw: not drawn into the old one (a gap the model fills).
    slim = faceswap.jaw_guide(old, _face_points(30, 10, 400, 50), facing, facing)
    centre = old[27:36].mean(axis=0)
    assert all(np.linalg.norm(slim[k] - centre) >= np.linalg.norm(old[k] - centre) - 1e-6 for k in faceswap.JAW)


def test_a_head_softened_into_someone_else_is_softened_less(monkeypatch):
    picture = Image.new("RGB", (40, 40))
    tried = []

    def settle(drawn, swapped, changed, photo, found, over=None, features=None):
        tried.append((over, features))
        return Image.new("RGB", (40, 40), (len(tried), 0, 0))

    # As swapped 0.9 alike; softened fully 0.5 (someone else), less 0.7, less still 0.8.
    alike = {(0, 0, 0): 0.9, (1, 0, 0): 0.5, (2, 0, 0): 0.7, (3, 0, 0): 0.8}
    monkeypatch.setattr(faceswap, "settle_heads", settle)
    monkeypatch.setattr(faceswap, "likeness", lambda img, who, area: alike[img.getpixel((0, 0))])
    head = faceswap.Head(None, Image.new("L", (40, 40), 255), Image.new("L", (40, 40)), None)
    out, clean, kept = faceswap.settle_keeping(picture, picture, picture, picture, [head])
    assert clean == 0.9 and kept >= faceswap.KEEP_IDENTITY * clean
    assert tried[0] == (None, None) and len(tried) == 3  # the full softening first, then less until alike enough
    # Less first on the eyes, brows, nose and mouth alone, still as soft round them.
    assert tried[1] == (None, faceswap.GENTLER_FEATURES) and tried[2][0] is not None


def test_the_persons_own_skin_marks_land_on_the_same_place_of_the_new_face():
    import cv2

    # The person's photo: an even face with one dark mole on the left cheek (between points
    # 3 and 31); the new face: the same face, smaller and elsewhere, mole-free.
    own = _face_points(200, 160, 100, 200)
    photo = np.full((600, 500, 3), (200, 150, 120), np.uint8)
    mole = ((own[3] + own[31]) / 2).round().astype(int)
    cv2.circle(photo, tuple(int(v) for v in mole), 6, (90, 60, 50), -1)
    new = own * 0.5 + [300, 40]
    out = np.full((400, 600, 3), (200, 150, 120), np.uint8)
    head = faceswap.Head(None, Image.new("L", (600, 400), 255), Image.new("L", (600, 400)), new, (photo, own))
    done = faceswap._own_skin(out, head, new)
    at = ((new[3] + new[31]) / 2).round().astype(int)
    away = ((new[13] + new[35]) / 2).round().astype(int)  # the other cheek
    darker = lambda xy: int(out[xy[1], xy[0]].sum()) - int(done[xy[1], xy[0]].sum())
    assert darker(at) > 20 and abs(darker(away)) < darker(at) / 4

    # The face's edge against a dark background in the photo is not a mark: no line comes of
    # it on the new face (a face turned three quarters drew one down the cheek).
    edged = np.zeros_like(photo)
    cv2.fillConvexPoly(edged, cv2.convexHull(np.round(own[:27]).astype(np.int32)), (200, 150, 120))
    head = faceswap.Head(None, head.area, head.below, new, (edged, own))
    done = faceswap._own_skin(out, head, new)
    rim = ((new[2] * 0.8 + new[30] * 0.2)).round().astype(int)  # just inside the jaw line
    assert abs(darker(rim)) < 8

    # The cheek's light beside the nose's shadow (a turned face) shrunk onto a smaller face is
    # not drawn as a sharp light and dark line down the cheek.
    lit = photo.copy()
    side = int(round(own[31][0]))
    lit[:, side - 30:side - 12] = (235, 185, 155)
    lit[:, side - 12:side] = (120, 85, 70)
    lit = cv2.GaussianBlur(lit, (0, 0), 4)  # soft, as light on skin is
    head = faceswap.Head(None, head.area, head.below, new, (lit, own))
    done = faceswap._own_skin(out, head, new)
    step = np.abs(np.diff(done.astype(int).sum(-1) - out.astype(int).sum(-1), axis=1)).max()
    assert step < 20


def test_the_line_the_model_draws_just_outside_the_head_is_not_kept(monkeypatch):
    import faces

    monkeypatch.setattr(faces, "find", lambda img: [])
    monkeypatch.setattr(faces, "person_mask", lambda img, grow=0: Image.new("L", img.size, 255))
    photo = Image.new("RGB", (200, 200), (120, 160, 120))
    area = Image.new("L", (200, 200), 0)
    ImageDraw.Draw(area).ellipse((50, 50, 150, 150), fill=255)
    drawn = photo.copy()
    ImageDraw.Draw(drawn).ellipse((50, 50, 150, 150), fill=(200, 150, 120))
    ImageDraw.Draw(drawn).ellipse((47, 47, 153, 153), outline=(40, 40, 40), width=2)  # the dotted line
    head = faceswap.Head(None, area, Image.new("L", (200, 200)), None)
    out = faceswap.settle_heads(drawn, drawn, Image.new("L", (200, 200)), photo, [head])
    assert sum(abs(a - b) for a, b in zip(out.getpixel((100, 48)), (120, 160, 120))) < 15  # the photo outside
    assert sum(abs(a - b) for a, b in zip(out.getpixel((100, 100)), (200, 150, 120))) < 40  # the head inside


def test_the_judges_share_one_scale_that_expects_less_of_a_blurry_face():
    # Each judge's own raw number for "a stranger" and "the same person" differ (SFace reads
    # strangers higher); on the common scale both mean the same.
    for judge in ("arcface", "sface"):
        sharp = [faceswap.scaled(c / 100, judge, 3.2) for c in range(0, 101, 5)]
        assert sharp == sorted(sharp) and sharp[0] == 0 and sharp[-1] == 100
        # The same raw likeness counts for more on a blurry face (blur lowers even a true match).
        assert faceswap.scaled(0.5, judge, 1.5) > faceswap.scaled(0.5, judge, 3.2)
    # A raw number that is a stranger's for SFace is not one for ArcFace.
    assert faceswap.scaled(0.22, "sface", 3.2) < faceswap.scaled(0.22, "arcface", 3.2)


def test_a_blurred_face_has_less_detail():
    import cv2

    rng = np.random.default_rng(0)
    rgb = (rng.random((200, 200, 3)) * 255).astype(np.uint8)
    kps = [[80, 90], [120, 90], [100, 110], [85, 130], [115, 130]]
    soft = cv2.resize(cv2.resize(rgb, (50, 50), interpolation=cv2.INTER_AREA), (200, 200))
    assert faceswap.face_detail(soft, kps) < faceswap.face_detail(rgb, kps)


def test_the_pose_is_drawn_the_same_from_an_array_or_a_list_of_points():
    # The head's points come as a numpy array (face_points) or, from jaw_guide and older
    # callers, as pairs: the pose ControlNet must get the same picture either way, never a
    # tuple where a tensor or array is wanted.
    pts = np.array([[20.0 + i, 30.0 + (i % 5)] for i in range(68)], dtype=np.float32)
    box, size = (10, 20, 110, 120), (64, 64)
    a = faceswap.pose_image(pts, box, size)
    b = faceswap.pose_image([tuple(p) for p in pts.tolist()], box, size)
    assert a.size == size and a.mode == "RGB"
    assert a.tobytes() == b.tobytes() and a.getbbox() is not None


def test_hair_numbers_read_the_same_for_the_same_hair_at_any_size_or_tilt_and_never_guess():
    import cv2

    face = face_at(100, 100, 112)
    kps = np.array(face["kps"])
    hair = np.zeros((400, 400), bool)
    hair[60:150, 110:200] = True  # over the head
    got = faceswap.hair_metrics(hair, kps)
    assert got["top"] > 0 and got["low"] < got["top"]  # above the eyes
    assert abs(got["across"]) < 0.3 * got["width"]  # over the face's middle

    # Twice as big, and tilted: the same numbers (it is the same hair on the same face).
    for m in (np.float64([[2, 0, 0], [0, 2, 0]]), cv2.getRotationMatrix2D((200, 200), 25, 1.0)):
        moved = cv2.warpAffine(hair.astype(np.uint8) * 255, m, (800, 800), flags=cv2.INTER_NEAREST) > 127
        other = cv2.transform(kps[None], m)[0]
        again = faceswap.hair_metrics(moved, other)
        for key in ("width", "height", "top", "across", "area"):
            assert abs(again[key] - got[key]) < 0.1 * max(1.0, abs(got[key])), key

    none = faceswap.hair_metrics(np.zeros((400, 400), bool), kps)
    assert none["area"] == 0 and none["top"] is None  # no hair: nothing made up
    flat = faceswap.hair_metrics(hair, np.zeros((5, 2)))  # a face with no size
    assert all(v is None or np.isfinite(v) for v in flat.values())

    same = faceswap.hair_pose(kps, kps)
    assert same["turn_gap"] == 0 and abs(same["roll_gap"]) < 1e-6
    assert same["pitch_gap"] is None  # not read from five points: not guessed
    tilted = faceswap.hair_pose(kps, cv2.transform(kps[None], cv2.getRotationMatrix2D((150, 150), 20, 1.0))[0])
    assert 15 < abs(tilted["roll_gap"]) < 25


def test_old_hair_left_where_the_new_hair_is_not_is_told_apart_from_old_hair_drawn_over():
    photo = Image.new("RGB", (100, 100), (30, 20, 10))
    old = np.zeros((100, 100), bool)
    old[10:40, 10:90] = True
    new = np.zeros((100, 100), bool)
    new[10:40, 10:50] = True  # the new hair covers the left half of the old
    assert faceswap.old_hair_left(old, new, photo, photo)["old_unchanged"] == 1.0  # all the rest still there
    drawn = photo.copy()
    drawn.paste((200, 200, 200), (50, 10, 90, 40))  # the rest drawn over
    left = faceswap.old_hair_left(old, new, photo, drawn, still=np.zeros((100, 100), bool))
    assert left["old_unchanged"] == 0 and left["old_still_hair"] == 0
    assert faceswap.old_hair_left(old, old, photo, photo) == {"old_unchanged": None, "old_still_hair": None}


def test_where_the_hair_is_measured_is_where_put_hair_puts_it(monkeypatch):
    import faces

    source = Image.new("RGB", (400, 400), (90, 70, 60))
    src_face = face_at(100, 100, 200)
    hair = np.zeros((400, 400), bool)
    hair[60:150, 120:280] = True
    monkeypatch.setattr(faceswap, "_part_in_photo", lambda rgb, kps, label: hair.copy() if label == faceswap.HAIR_LABEL else None)
    photo = Image.new("RGB", (600, 500), (60, 50, 40))
    old_face = face_at(250, 150, 112)
    monkeypatch.setattr(faces, "find", lambda img: [src_face] if img.size == source.size else [old_face])
    got = faceswap.hair_in(source)
    area = Image.new("L", photo.size, 0)
    area.paste(255, (200, 60, 420, 300))
    head = faceswap.Head(None, area, area, None)
    _, _, keep = faceswap.put_hair(photo, photo, got, head)
    kept = np.asarray(keep) > 127
    placed = faceswap.placed_hair(got, faceswap.old_face_kps(photo, head), photo.size)
    assert kept.any() and not (kept & ~placed).any()  # all the hair kept lies in what is measured


def test_hair_goes_only_on_a_face_looking_the_same_way_as_its_own():
    front = np.array(face_at(100, 100, 112)["kps"], dtype=np.float64)

    def turned(by):  # the nose moved across by `by` eye distances
        k = front.copy()
        k[2, 0] += by * (k[1, 0] - k[0, 0])
        return k

    assert not faceswap.hair_turned_away(front, front)
    assert not faceswap.hair_turned_away(turned(0.2), turned(0.3))  # the same way, a little more
    assert faceswap.hair_turned_away(turned(0.36), turned(-0.23))  # opposite sides (takım)
    assert not faceswap.hair_turned_away(turned(0.36), turned(-0.06))  # a turned selfie on a face looking at us (ceket)
    assert faceswap.hair_turned_away(turned(0.6), front)  # far apart
    big = front * 3  # the same faces at another size: the same answer
    assert faceswap.hair_turned_away(turned(0.36) * 3, turned(-0.23) * 3) and not faceswap.hair_turned_away(big, big)


def test_the_hair_is_sized_by_the_faces_widths_too_but_only_a_little():
    assert faceswap._hair_scale(50, 100, None) == 2  # by the heights alone
    assert faceswap._hair_scale(50, 100, (40, None)) == 2  # a width not read: as before
    assert faceswap._hair_scale(50, 100, (40, 80)) == pytest.approx(2)  # widths agree
    wider = faceswap._hair_scale(50, 100, (40, 100))  # this face wider than the heights say
    assert 2 < wider <= 2 * (1 + faceswap.HAIR_WIDE) + 1e-9
    assert faceswap._hair_scale(50, 100, (40, 10)) >= 2 * (1 - faceswap.HAIR_WIDE) - 1e-9  # never far

    face = face_at(100, 100, 112)
    kps = np.array(face["kps"])
    rgb = np.zeros((400, 400, 3), np.uint8)
    skin = np.zeros((400, 400), bool)
    skin[90:240, 110:200] = True

    def parts(rgb, k, label):
        return skin.copy() if label == faceswap.SKIN_LABEL else None

    import pytest as _pytest
    mp = _pytest.MonkeyPatch()
    mp.setattr(faceswap, "_part_in_photo", parts)
    narrow = faceswap.face_width(rgb, kps)
    skin[90:240, 90:220] = True
    assert narrow is not None and faceswap.face_width(rgb, kps) > narrow  # wider cheeks read wider
    mp.setattr(faceswap, "_part_in_photo", lambda *a: None)
    assert faceswap.face_width(rgb, kps) is None  # no model: not guessed
    mp.undo()


def test_the_far_side_settings_are_held_to_0_to_1_and_paste_and_head_each_read_their_own(monkeypatch):
    import cv2

    import faces

    for raw, want in (("5", 1.0), ("-1", 0.0), ("0.3", 0.3), ("abc", 0.6), ("", 0.6), ("nan", 0.6)):
        monkeypatch.setenv("LOCAL_X", raw)
        assert faceswap.far_side_amount("LOCAL_X", 0.6) == want, raw

    # Paste (most not given) reads LOCAL_FAR_SIDE only: off there, nothing filled, whatever
    # the head swap's setting; and asked for more than all, no more than all.
    image = np.full((300, 300, 3), 20, np.uint8)
    cv2.ellipse(image, (140, 160), (60, 80), 0, 0, 360, (200, 150, 120), -1)
    image[:, 190:] = 20
    points = [[110, 130], [165, 130], [170, 165], [118, 200], [160, 200]]
    front = [[110, 130], [170, 130], [140, 165], [115, 200], [165, 200]]
    monkeypatch.setenv("LOCAL_FAR_SIDE", "0")
    monkeypatch.setenv("LOCAL_HEAD_FAR_SIDE", "1")
    out, filled = faceswap._fill_far_side(image.copy(), image, points, points, front)
    assert (out == image).all() and not filled.any()
    full, _ = faceswap._fill_far_side(image.copy(), image, points, points, front, 1.0)
    over, _ = faceswap._fill_far_side(image.copy(), image, points, points, front, 5.0)
    assert (over == full).all()

    # The head swap reads LOCAL_HEAD_FAR_SIDE only (off by default), or what it is given.
    turned = face_at(100, 100, 112)
    turned["kps"][2][0] += 25
    source, target = Image.new("RGB", (400, 400), (200, 150, 120)), Image.new("RGB", (600, 400), (200, 150, 120))
    monkeypatch.setattr(faces, "find", lambda img: [turned] if img.size == source.size else [face_at(250, 100, 112)])
    monkeypatch.setattr(faces, "person_mask", lambda img, grow=0: Image.new("L", img.size, 255))
    asked = []
    monkeypatch.setattr(faceswap, "_fill_far_side", lambda placed, image, points, landing, kps, most=None: (
        asked.append(most) or placed, np.zeros(placed.shape[:2], np.float32)))
    monkeypatch.setenv("LOCAL_FAR_SIDE", "1")
    monkeypatch.delenv("LOCAL_HEAD_FAR_SIDE")
    faceswap.head(target, source)
    monkeypatch.setenv("LOCAL_HEAD_FAR_SIDE", "0.5")
    faceswap.head(target, source)
    faceswap.head(target, source, far_side=0.7)
    monkeypatch.setenv("LOCAL_HEAD_FAR_SIDE", "3")
    faceswap.head(target, source)
    assert asked == [0.0, 0.5, 0.7, 1.0]  # paste's setting does not turn it on in the head swap


def test_a_chin_the_model_drew_paler_than_the_swapped_face_is_brought_to_its_light():
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")

    h, w = 60, 40
    swapped = np.full((h, w, 3), 130, np.uint8)  # the swapped face
    drawn = np.full((h, w, 3), 170, np.uint8)    # the model's face: paler
    below = np.zeros((h, w), np.float32)
    below[10:40] = 1.0                           # the swapped part ends under the mouth
    keep = below.copy()
    head = np.zeros((h, w), np.float32)
    head[0:44] = 255                             # the area stops above the chin (40-48)
    out = faceswap._chin_as_swapped(drawn, swapped, keep, below, head)
    for y in (42, 46):  # in the area, and the chin just under it
        assert abs(int(out[y, 20, 0]) - 130) < abs(int(drawn[y, 20, 0]) - 130) / 2
    # The forehead and hair above stay as the model drew them, and so does what is far below.
    assert (out[2, 20] == drawn[2, 20]).all() and (out[59, 20] == drawn[59, 20]).all()
