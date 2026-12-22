"""local_ai's choices that need no model or graphics card: precision, model, black pictures."""

import io
import json
import types
import pytest
from PIL import Image

import local_ai


@pytest.fixture
def card(monkeypatch, tmp_path):
    """A pretend CUDA card; returns a setter for its name and memory."""
    monkeypatch.setattr(local_ai, "STATE", str(tmp_path / "state.json"))
    monkeypatch.setattr(local_ai, "HERE", str(tmp_path))
    monkeypatch.setattr(local_ai, "device", lambda: "cuda")
    monkeypatch.delenv("LOCAL_GEN_MODEL", raising=False)
    monkeypatch.setattr(local_ai, "unload", lambda: None)
    monkeypatch.setattr(local_ai, "total_ram_gb", lambda: 16.0)
    monkeypatch.delenv("LOCAL_FP32", raising=False)

    def use(name: str, gb: float) -> None:
        monkeypatch.setattr(local_ai, "gpu", lambda: (name, gb))

    return use


def picture(value: int) -> Image.Image:
    return Image.new("RGB", (8, 8), (value, value, value))


def test_small_cards_use_the_small_model_in_half_precision(card):
    card("NVIDIA GeForce GTX 1650", 4.0)
    assert not local_ai.full_precision() and local_ai.gen_model() == "stabilityai/sd-turbo"
    assert local_ai.needs_cudnn_benchmark("NVIDIA GeForce GTX 1650")
    card("NVIDIA GeForce RTX 4060 Laptop GPU", 8.0)
    assert not local_ai.full_precision() and local_ai.gen_model() == "stabilityai/sdxl-turbo"
    assert not local_ai.needs_cudnn_benchmark("NVIDIA GeForce RTX 4060 Laptop GPU")


def test_a_black_picture_is_retried_in_full_precision_and_remembered(card):
    card("NVIDIA GeForce RTX 3050", 8.0)
    assert local_ai.gen_model() == "stabilityai/sdxl-turbo"
    results = iter([picture(0), picture(0), picture(120)])  # black, black the safe way too, then fp32
    out = local_ai._checked(lambda: next(results))
    assert not local_ai.is_black(out)
    assert local_ai.full_precision()  # kept for the next start
    assert local_ai.gen_model() == "stabilityai/sd-turbo"


def test_a_computer_short_of_memory_is_not_switched_to_full_precision(card, monkeypatch):
    # fp32 doubles the models in memory: on 8 GB it froze the whole computer, every picture.
    card("NVIDIA GeForce GTX 1650", 4.0)
    monkeypatch.setattr(local_ai, "total_ram_gb", lambda: 8.0)
    monkeypatch.setattr(local_ai, "cudnn_off_for_fp16", lambda: False)  # tried before, see below
    results = iter([picture(0), picture(0), picture(120)])
    with pytest.raises(RuntimeError, match="fp32"):
        local_ai._checked(lambda: next(results))
    assert not local_ai.full_precision()
    local_ai.remember_full_precision("an earlier version")  # remembered before this fix
    assert not local_ai.full_precision()
    monkeypatch.setenv("LOCAL_FP32", "1")  # asked for by hand: kept
    assert local_ai.full_precision()


def test_memory_that_cannot_be_read_is_not_enough_for_fp32(card, monkeypatch):
    card("NVIDIA GeForce GTX 1650", 4.0)
    monkeypatch.setattr(local_ai, "total_ram_gb", lambda: 0.0)
    assert not local_ai.fp32_affordable()
    monkeypatch.setenv("LOCAL_FP32", "1")  # asked for by hand
    assert local_ai.full_precision()


def test_a_black_picture_is_drawn_again_smaller_before_anything_else(card, monkeypatch):
    # 8 GB of memory: no fp32. The retry is the safe way: smaller, and in one pass.
    card("NVIDIA GeForce GTX 1650", 4.0)
    monkeypatch.setattr(local_ai, "total_ram_gb", lambda: 8.0)
    monkeypatch.setattr(local_ai, "cudnn_off_for_fp16", lambda: False)
    sides, edits = [], []

    def make():
        sides.append(local_ai.work_side())
        edits.append(local_ai.edit_side())
        return picture(0 if len(sides) == 1 else 120)

    out = local_ai._checked(make)
    assert not local_ai.is_black(out) and not local_ai.full_precision()
    assert sides[1] < sides[0] and edits[1] < edits[0]
    assert local_ai.work_side() == sides[0]  # only that retry


def test_a_black_picture_says_whether_fp16_overflowed(card, monkeypatch):
    card("NVIDIA GeForce GTX 1650", 4.0)
    monkeypatch.setattr(local_ai, "total_ram_gb", lambda: 8.0)
    monkeypatch.setattr(local_ai, "cudnn_off_for_fp16", lambda: False)
    with pytest.raises(RuntimeError, match="NaN kaydı yok"):
        local_ai._checked(lambda: picture(0))

    def overflowing():
        local_ai._note("NaN in the model's latents before decoding")
        return picture(0)

    with pytest.raises(RuntimeError, match=r"taştı \(NaN\)"):
        local_ai._checked(overflowing)


def test_a_whole_picture_edit_is_drawn_smaller_on_a_small_card(card):
    local_ai.set_speed("balanced")
    card("NVIDIA GeForce GTX 1650", 4.0)
    small = local_ai.edit_side()
    card("NVIDIA GeForce RTX 3070", 8.0)
    assert small < local_ai.edit_side()


def test_the_app_tells_the_card_and_model_without_loading_torch(monkeypatch, tmp_path):
    # /api/health showed device and model as null: the app process never loads torch.
    import sys

    import disk

    monkeypatch.setattr(local_ai, "STATE", str(tmp_path / "state.json"))
    monkeypatch.setattr(local_ai, "available", lambda: True)
    monkeypatch.setattr(local_ai, "_device", None)
    monkeypatch.setattr(local_ai, "_card", None)
    monkeypatch.delenv("LOCAL_GEN_MODEL", raising=False)
    monkeypatch.setitem(sys.modules, "torch", None)  # any import of torch fails
    monkeypatch.setattr(disk, "card_name", lambda: "NVIDIA GeForce GTX 1650")
    monkeypatch.setattr(disk, "card_memory_gb", lambda: 4.0)
    info = local_ai.describe_without_torch()
    assert info["device"] == "cuda" and "GTX 1650" in info["card"] and info["model"] == "stabilityai/sd-turbo"
    monkeypatch.setattr(local_ai, "_card", None)
    monkeypatch.setattr(disk, "card_name", lambda: "")
    assert local_ai.describe_without_torch()["device"] == "cpu"


def test_what_a_fill_must_not_draw_reaches_the_model_within_its_77_tokens():
    # The redraw's "no child face, no collar, no glasses" came after NEGATIVE, past the 77
    # tokens the model reads, and were cut off.
    from types import SimpleNamespace

    class Words:  # a token for each word, and the start and end marks
        model_max_length = 30

        def __call__(self, text):
            return SimpleNamespace(input_ids=[0] * (len(text.replace(",", " ").split()) + 2))

    sent = {}

    class Pipe:
        tokenizer = Words()

        def __call__(self, **kw):
            sent.update(kw)
            return SimpleNamespace(images=[Image.new("RGB", (64, 64))])

    crop = Image.new("RGB", (64, 64))
    local_ai._fill_once(Pipe(), "photo of a person", False, True, crop, Image.new("L", (64, 64), 255), 64, 64, 0.7,
                        avoid=local_ai.CHILD_FACE + local_ai.NO_GLASSES)
    negative = sent["negative_prompt"]
    assert len(Words()(negative).input_ids) <= Words.model_max_length
    assert "baby face" in negative and "sunglasses" in negative  # kept: they come first
    assert negative.split(", ")[-1] in local_ai.NEGATIVE  # cut at a whole term


def test_a_head_drawn_again_is_told_not_to_get_earrings(monkeypatch):
    # The redraw put a white stud in the ear that neither the meme nor the face photo had.
    from types import SimpleNamespace

    import faceswap

    avoided = []

    def fill(prompt, picture, mask, strength, **kw):
        avoided.append(kw["avoid"])
        return picture, mask

    monkeypatch.setattr(local_ai, "_inpaint", lambda: (object(), True))
    monkeypatch.setattr(local_ai, "_face_id_on", lambda pipe: True)
    monkeypatch.setattr(local_ai, "_face_id_off", lambda pipe: None, raising=False)
    monkeypatch.setattr(local_ai, "_fill", fill)
    monkeypatch.setattr(local_ai, "_checked", lambda make, drawn=None: make())
    monkeypatch.setattr(faceswap, "likeness", lambda *a: 0.5)
    head = SimpleNamespace(area=Image.new("L", (64, 64), 255), who=None, guide=None, points=None)
    for glasses in (False, True):
        avoided.clear()
        assert local_ai._redraw_heads(Image.new("RGB", (64, 64)), [head], glasses=glasses) is not None
        assert avoided and all("earrings" in a for a in avoided)


def test_a_picture_black_also_in_full_precision_is_an_error(card):
    card("NVIDIA GeForce GTX 1650", 4.0)
    local_ai.remember_full_precision("test")
    with pytest.raises(RuntimeError, match="siyah"):
        local_ai._checked(lambda: picture(0))


def test_dark_but_real_pictures_are_not_black():
    img = picture(0)
    img.putpixel((3, 3), (40, 30, 20))
    assert not local_ai.is_black(img)


def test_only_one_model_is_kept_in_memory(card, monkeypatch):
    card("NVIDIA GeForce GTX 1650", 4.0)
    loaded = []

    class Loader:
        @staticmethod
        def from_pretrained(model, **kw):
            class Pipe:
                def set_progress_bar_config(self, **_):
                    pass

            loaded.append(model)
            return Pipe()

    monkeypatch.setattr(local_ai, "_place", lambda *a: None)
    monkeypatch.setattr(local_ai, "unload", local_ai._pipes.clear)
    from types import SimpleNamespace

    fake_torch = SimpleNamespace(float32="f32", float16="f16", backends=SimpleNamespace(cudnn=SimpleNamespace(benchmark=False)))
    monkeypatch.setitem(__import__("sys").modules, "torch", fake_torch)
    local_ai._pipes.clear()
    local_ai._load("text2img", "gen", Loader)
    local_ai._load("instruct", "edit", Loader)
    assert list(local_ai._pipes) == ["instruct:edit"] and loaded == ["gen", "edit"]
    assert fake_torch.backends.cudnn.benchmark  # the GTX 16 fp16 fix
    local_ai._pipes.clear()


def test_total_ram_is_read():
    assert local_ai.total_ram_gb() > 0


def test_turkish_prompts_are_recognised_and_english_ones_left_alone():
    assert local_ai.looks_turkish("güneş gözlüklü bir kedi")
    assert local_ai.looks_turkish("kedi ve kopek")  # no Turkish letters
    assert not local_ai.looks_turkish("a cat wearing sunglasses")
    assert local_ai.english("a cat wearing sunglasses") == "a cat wearing sunglasses"


def test_without_the_translator_the_prompt_goes_as_written(monkeypatch, tmp_path):
    monkeypatch.setattr(local_ai, "HERE", str(tmp_path))

    def missing():
        raise RuntimeError("not downloaded")

    monkeypatch.setattr(local_ai, "_load_translator", missing)
    assert local_ai.english("güneş gözlüklü bir kedi") == "güneş gözlüklü bir kedi"


def test_the_crop_holds_the_painted_area_and_stays_inside_the_picture():
    area = Image.new("L", (1000, 600), 0)
    area.paste(255, (900, 500, 990, 590))  # a corner
    x0, y0, x1, y1 = local_ai.crop_box(area)
    assert 0 <= x0 <= 900 and 0 <= y0 <= 500 and 990 <= x1 <= 1000 and 590 <= y1 <= 600
    assert x1 - x0 >= 512 and y1 - y0 >= 512  # room around it for the model to see
    assert local_ai.crop_box(Image.new("L", (100, 100), 0)) is None


class FillPipe:
    """Paints everything it is given white; reports the first `hidden` results hidden."""

    def __init__(self, hidden=0):
        self.hidden = hidden
        self.prompts = []

    def __call__(self, image, width, height, prompt, **kw):
        from types import SimpleNamespace

        self.prompts.append(prompt)
        self.negatives = getattr(self, "negatives", []) + [kw.get("negative_prompt", "")]
        self.control = kw.get("control_image")
        self.strengths = getattr(self, "strengths", []) + [kw.get("strength")]
        flagged = len(self.prompts) <= self.hidden
        return SimpleNamespace(images=[Image.new("RGB", (width, height), (255, 255, 255))], nsfw_content_detected=[flagged])


def masked(size, box):
    mask = Image.new("RGBA", size, (0, 0, 0, 255))
    mask.paste((0, 0, 0, 0), box)
    return mask


def test_only_the_painted_area_changes(card, monkeypatch):
    card("NVIDIA GeForce GTX 1650", 4.0)
    monkeypatch.setattr(local_ai, "_inpaint", lambda: (FillPipe(), True))
    photo = Image.new("RGB", (800, 600), (10, 120, 40))
    out = Image.open(__import__("io").BytesIO(local_ai.edit("muscular arms", photo, masked((800, 600), (300, 200, 400, 300)))))
    assert out.size == photo.size
    assert out.getpixel((350, 250)) == (255, 255, 255)  # filled
    for far in ((0, 0), (799, 599), (100, 250), (600, 250)):
        assert out.getpixel(far) == (10, 120, 40)  # the rest is the photo itself


def test_a_hidden_result_is_reported_and_not_taken_for_the_fp16_fault(card, monkeypatch):
    card("NVIDIA GeForce GTX 1650", 4.0)
    monkeypatch.setattr(local_ai, "_inpaint", lambda: (FillPipe(hidden=99), True))
    with pytest.raises(local_ai.Blocked, match="güvenlik"):
        local_ai.edit("x", Image.new("RGB", (64, 64)), masked((64, 64), (0, 0, 32, 32)))
    assert not local_ai.full_precision()


def test_a_hidden_fill_is_drawn_again_dressed(card, monkeypatch):
    card("NVIDIA GeForce GTX 1650", 4.0)
    pipe = FillPipe(hidden=1)
    monkeypatch.setattr(local_ai, "_inpaint", lambda: (pipe, True))
    out = Image.open(__import__("io").BytesIO(local_ai.edit("muscular arms", Image.new("RGB", (64, 64)), masked((64, 64), (0, 0, 32, 32)))))
    assert out.getpixel((10, 10)) == (255, 255, 255)  # the second try was used
    assert len(pipe.prompts) >= 2 and "clothed" in pipe.prompts[1] and "clothed" not in pipe.prompts[0]


def test_turkish_words_added_to_an_english_description_are_translated_alone(monkeypatch):
    import contextlib
    import sys
    from types import SimpleNamespace

    seen = []

    class Tok:
        def __call__(self, texts, **_):
            seen.extend(texts)
            return {"texts": texts}

        def decode(self, out, **_):
            return f"<{out}>"

    model = SimpleNamespace(generate=lambda texts, **_: texts)
    monkeypatch.setattr(local_ai, "_load_translator", lambda: (Tok(), model))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(no_grad=contextlib.nullcontext))
    out = local_ai.english("a person as a wizard, pointed hat, güneş gözlüklü")
    assert seen == ["güneş gözlüklü"]
    assert out == "a person as a wizard, pointed hat, <güneş gözlüklü>"  # only that piece replaced
    seen.clear()
    local_ai.english("güneş gözlüklü, şapkalı bir kedi")  # all Turkish: one piece, for context
    assert seen == ["güneş gözlüklü, şapkalı bir kedi"]
    seen.clear()
    assert local_ai.english("güneş gözlüklü, şapkalı bir kedi") == "<güneş gözlüklü, şapkalı bir kedi>"
    assert seen == []  # the second identical request comes from the text cache


def test_what_the_user_wrote_is_never_written_to_the_log(monkeypatch):
    import contextlib
    import sys
    from types import SimpleNamespace

    class Tok:
        def __call__(self, texts, **_):
            return {"texts": texts}

        def decode(self, out, **_):
            return "a sleepy cat named Zeynep"

    notes = []
    monkeypatch.setattr(local_ai, "_note", notes.append)
    monkeypatch.setattr(local_ai, "_load_translator", lambda: (Tok(), SimpleNamespace(generate=lambda texts, **_: texts)))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(no_grad=contextlib.nullcontext))
    assert local_ai.english("Zeynep'in uykulu kedisi gözlüklü") == "a sleepy cat named Zeynep"
    assert notes and not any("Zeynep" in n or "kedi" in n or "cat" in n for n in notes)


def test_faces_are_given_in_the_photo_own_pixels_biggest_first(monkeypatch):
    import sys
    from types import SimpleNamespace

    import numpy as np

    import faces

    class Detector:
        def detect(self, bgr):
            assert max(bgr.shape[:2]) <= faces.SEARCH_SIDE  # searched in a smaller copy
            return 1, np.array([[10, 10, 20, 20, 0.9], [100, 50, 60, 80, 0.95], [500, 300, 40, 40, 0.8]])

    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace(FaceDetectorYN=SimpleNamespace(create=lambda *a: Detector())))
    found = faces.find(Image.new("RGB", (2048, 1536)))
    assert [f["w"] * f["h"] for f in found] == sorted((f["w"] * f["h"] for f in found), reverse=True)
    big = found[0]
    assert (big["x"], big["y"], big["w"], big["h"]) == (200, 100, 120, 160)  # scaled back up by 2
    edge = next(f for f in found if f["x"] == 1000)
    assert edge["y"] + edge["h"] <= 1536 and edge["x"] + edge["w"] <= 2048  # kept inside the photo


def test_a_model_already_here_is_used_before_downloading_a_better_one(card, monkeypatch):
    """The setup downloads the best inpainting model; until then a request must not stall on it."""
    import sys
    from types import SimpleNamespace

    card("NVIDIA GeForce GTX 1650", 4.0)
    cached = {local_ai.INPAINT_MODELS[2]}
    downloads = []

    class Loader:
        @staticmethod
        def from_pretrained(model, local_files_only, **_):
            if not local_files_only:
                downloads.append(model)
            if local_files_only and model not in cached:
                raise OSError("not cached")
            return SimpleNamespace(set_progress_bar_config=lambda **_: None, scheduler=SimpleNamespace(config={}))

    monkeypatch.setattr(local_ai, "_place", lambda *a: None)
    monkeypatch.setattr(local_ai, "unload", local_ai._pipes.clear)
    monkeypatch.setitem(sys.modules, "diffusers", SimpleNamespace(
        AutoPipelineForInpainting=Loader,
        DPMSolverMultistepScheduler=SimpleNamespace(from_config=lambda *a, **k: "dpm"),
    ))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(float32="f32", float16="f16", backends=SimpleNamespace(cudnn=SimpleNamespace(benchmark=False))))
    monkeypatch.delenv("LOCAL_INPAINT_MODEL", raising=False)
    local_ai._pipes.clear()
    pipe, dedicated = local_ai._inpaint()
    assert dedicated and downloads == [] and list(local_ai._pipes) == [f"inpaint:{local_ai.INPAINT_MODELS[2]}"]
    assert pipe.scheduler == "dpm"
    local_ai._pipes.clear()


def test_muscles_keep_the_middle_of_the_shirt_and_what_is_below_the_person(monkeypatch):
    pytest.importorskip("cv2")
    import faces

    photo = Image.new("RGB", (400, 400), (240, 240, 240))  # a white room
    photo.paste((20, 20, 20), (100, 100, 300, 300))  # a black shirt...
    photo.paste((250, 250, 250), (170, 180, 230, 200))  # ...with a print in the middle
    photo.paste((224, 172, 140), (60, 120, 100, 300))  # a bare arm
    photo.paste((224, 172, 140), (240, 175, 270, 215))  # a hand held in front of the shirt, by the print
    person = Image.new("L", photo.size, 0)
    person.paste(255, (60, 100, 300, 300))
    monkeypatch.setattr(faces, "person_mask", lambda img, grow=0: person.copy())
    area = faces.muscle_mask(photo, grow=20, keep=40)
    assert area.getpixel((80, 200)) == 255  # the arm
    assert area.getpixel((300, 200)) == 255 and area.getpixel((310, 200)) == 255  # the outline, and room to grow
    assert area.getpixel((200, 190)) == 0  # the print
    assert area.getpixel((250, 195)) == 255  # the hand
    assert area.getpixel((225, 190)) == 0  # the print next to the hand stays
    assert area.getpixel((200, 310)) == 0  # below the person


def test_in_a_whole_body_photo_muscles_stop_above_the_hands_and_legs_and_sleeves_are_seen(monkeypatch):
    pytest.importorskip("cv2")
    import faces

    # A person standing far off: a small face, a black jacket with long sleeves, legs and feet.
    photo = Image.new("RGB", (300, 600), (240, 240, 240))
    photo.paste((224, 172, 140), (135, 40, 165, 75))  # the face
    photo.paste((20, 20, 20), (90, 80, 210, 300))  # the jacket, sleeves down to the hands
    photo.paste((224, 172, 140), (80, 290, 100, 310))  # a hand
    photo.paste((30, 40, 90), (110, 300, 190, 560))  # the legs
    person = Image.new("L", photo.size, 0)
    for box in ((135, 40, 165, 75), (80, 80, 220, 310), (110, 300, 190, 560)):
        person.paste(255, box)
    monkeypatch.setattr(faces, "person_mask", lambda img, grow=0: person.copy())
    face = {"x": 135, "y": 40, "w": 30, "h": 35}
    area = faces.muscle_mask(photo, grow=12, keep=12, face=face)
    assert area.crop((80, 80, 220, 200)).getextrema()[1] == 255  # the shoulders and arms
    assert area.crop((0, 260, 300, 600)).getextrema()[1] == 0  # not the hands, legs or feet
    assert faces.arms_covered(photo, face)
    photo.paste((224, 172, 140), (90, 80, 110, 300))  # bare arms
    photo.paste((224, 172, 140), (190, 80, 210, 300))
    assert not faces.arms_covered(photo, face)


def test_a_character_follows_the_person_s_outline_so_the_figure_keeps_its_size():
    pytest.importorskip("cv2")
    photo, person = person_photo()
    figure = local_ai.lines_image(photo, person, 400, 400, "figure").convert("L")
    assert figure.crop((85, 120, 115, 400)).getextrema()[1] == 255  # the outline is held
    assert figure.crop((0, 0, 70, 400)).getextrema()[1] == 0  # the room is still free


def person_photo():
    """A dark shirt with a white print in a white room; the person is the shirt."""
    photo = Image.new("RGB", (400, 400), (240, 240, 240))
    photo.paste((20, 20, 20), (100, 100, 300, 400))
    photo.paste((250, 250, 250), (170, 200, 230, 215))
    person = Image.new("L", photo.size, 0)
    person.paste(255, (100, 100, 300, 400))
    return photo, person


def test_the_lines_kept_are_inside_the_person_and_not_on_the_outline():
    pytest.importorskip("cv2")
    photo, person = person_photo()
    lines = local_ai.lines_image(photo, person, 400, 400).convert("L")
    assert lines.crop((165, 195, 235, 220)).getextrema()[1] == 255  # the print's edges
    assert lines.crop((90, 90, 115, 400)).getextrema()[1] == 0  # the outline is free to move
    assert lines.crop((0, 0, 90, 400)).getextrema()[1] == 0  # the room is free to change
    assert local_ai.lines_image(photo, None, 400, 400) is None


def test_a_body_fill_follows_the_lines_and_works_without_them(card, monkeypatch):
    pytest.importorskip("cv2")
    card("NVIDIA GeForce GTX 1650", 4.0)
    photo, person = person_photo()
    plain, with_lines = FillPipe(), FillPipe()
    monkeypatch.setattr(local_ai, "_inpaint", lambda: (plain, True))
    monkeypatch.setattr(local_ai, "_person", lambda rgb: person)
    monkeypatch.setattr(local_ai, "_with_lines", lambda pipe: with_lines)
    mask = masked((400, 400), (100, 100, 300, 400))
    local_ai.edit("muscular", photo, mask, 0.8, lines=True)
    assert with_lines.prompts and not plain.prompts and with_lines.control is not None
    monkeypatch.setattr(local_ai, "_with_lines", lambda pipe: None)  # the ControlNet couldn't be had
    out = Image.open(__import__("io").BytesIO(local_ai.edit("muscular", photo, mask, 0.8, lines=True)))
    assert plain.prompts and plain.control is None and min(out.getpixel((200, 300))) > 200  # filled (white, toned a little to the photo)


def test_a_strong_fill_gets_a_light_last_touch_and_a_light_one_does_not(card, monkeypatch):
    card("NVIDIA GeForce GTX 1650", 4.0)
    photo = Image.new("RGB", (64, 64))
    for strength, touched in ((0.8, True), (0.3, False)):
        pipe = FillPipe()
        monkeypatch.setattr(local_ai, "_inpaint", lambda: (pipe, True))
        local_ai.edit("x", photo, masked((64, 64), (0, 0, 32, 32)), strength)
        assert (len(pipe.strengths) == 2) == touched
        if touched:
            assert pipe.strengths[1] < pipe.strengths[0]


def test_the_drawn_part_gets_the_grain_of_the_photo():
    import numpy as np

    rng = np.random.default_rng(1)
    photo = Image.fromarray(np.clip(128 + rng.normal(0, 8, (200, 200, 3)), 0, 255).astype(np.uint8))
    smooth = Image.new("RGB", (200, 200), (128, 128, 128))
    area = Image.new("L", (200, 200), 0)
    area.paste(255, (50, 50, 150, 150))
    out = np.asarray(local_ai.match_grain(smooth, photo, area), dtype=np.float32)
    assert out[60:140, 60:140].std() > 3  # grainy where drawn
    assert out[:40].std() == 0  # nothing added outside


def test_the_drawn_part_is_saved_as_low_a_jpeg_as_the_photo_was_and_a_clean_photo_stays_clean():
    import numpy as np

    rng = np.random.default_rng(2)
    yy, xx = np.mgrid[:256, :256]
    scene = (np.stack([xx, yy, (xx + yy) // 2], axis=-1) * 0.8 + rng.normal(0, 6, (256, 256, 3))).clip(0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(scene).save(buf, "JPEG", quality=15)
    photo = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    drawn = Image.fromarray(np.roll(scene, 40, axis=1))  # a new, clean face in the middle
    area = Image.new("L", (256, 256), 0)
    area.paste(255, (64, 64, 192, 192))
    filled = Image.composite(drawn, photo, area)
    inside = np.zeros((256, 256), bool)
    inside[64:192, 64:192] = True
    out = local_ai.match_jpeg(filled, photo, area)
    assert local_ai.blockiness(out, inside) > local_ai.blockiness(filled, inside) + 0.3
    assert (np.asarray(out)[:60] == np.asarray(filled)[:60]).all()  # nothing changes outside
    clean = Image.fromarray(scene)
    assert local_ai.match_jpeg(Image.composite(drawn, clean, area), clean, area) == Image.composite(drawn, clean, area)


class SkinPipe(FillPipe):
    """Paints everything it is given skin coloured."""

    def __call__(self, image, width, height, prompt, **kw):
        out = super().__call__(image, width, height, prompt, **kw)
        out.images = [Image.new("RGB", (width, height), (224, 172, 140))]
        return out


def checker_flags_everything(monkeypatch, face_px):
    monkeypatch.setattr(local_ai, "_checker", ("extractor", "checker"))
    monkeypatch.setattr(local_ai, "_unsafe", lambda img: True)
    monkeypatch.setattr(local_ai, "_face_px", lambda rgb: face_px)


def test_a_flagged_fill_that_bares_no_more_skin_is_shown(card, monkeypatch):
    card("NVIDIA GeForce GTX 1650", 4.0)
    checker_flags_everything(monkeypatch, face_px=40 * 40)
    pipe = FillPipe()  # draws white: no skin at all
    monkeypatch.setattr(local_ai, "_inpaint", lambda: (pipe, True))
    out = Image.open(__import__("io").BytesIO(local_ai.edit("muscular arms", Image.new("RGB", (200, 200)), masked((200, 200), (0, 0, 100, 100)))))
    assert out.getpixel((50, 50)) == (255, 255, 255)


def test_a_flagged_fill_that_bares_much_more_skin_stays_hidden(card, monkeypatch):
    card("NVIDIA GeForce GTX 1650", 4.0)
    checker_flags_everything(monkeypatch, face_px=20 * 20)
    monkeypatch.setattr(local_ai, "_inpaint", lambda: (SkinPipe(), True))
    with pytest.raises(local_ai.Blocked):
        local_ai.edit("muscular arms", Image.new("RGB", (400, 400)), masked((400, 400), (0, 0, 300, 300)))


def test_a_request_for_nudity_is_refused_before_drawing(card, monkeypatch):
    card("NVIDIA GeForce GTX 1650", 4.0)
    pipe = FillPipe()
    monkeypatch.setattr(local_ai, "_inpaint", lambda: (pipe, True))
    for prompt in ("make him naked", "çıplak yap", "Soyun"):
        with pytest.raises(local_ai.Blocked):
            local_ai.edit(prompt, Image.new("RGB", (64, 64)), masked((64, 64), (0, 0, 32, 32)))
    assert not pipe.prompts
    local_ai.edit("soya sosu", Image.new("RGB", (64, 64)), masked((64, 64), (0, 0, 32, 32)))  # not a word for undressing


def test_a_colour_cast_in_the_drawn_part_is_taken_off():
    pytest.importorskip("cv2")
    import numpy as np

    photo = Image.new("RGB", (200, 200), (100, 100, 100))
    filled = photo.copy()
    filled.paste((150, 120, 100), (50, 50, 150, 150))  # drawn warmer and brighter
    area = Image.new("L", (200, 200), 0)
    area.paste(255, (50, 50, 150, 150))
    out = np.asarray(local_ai.match_light(filled, photo, area), dtype=np.float32)
    before = np.abs(np.asarray(filled, dtype=np.float32)[100, 100] - 100).sum()
    assert np.abs(out[100, 100] - 100).sum() < before / 2  # much closer to the photo
    assert (out[10, 10] == 100).all()  # outside untouched


def test_a_drawn_part_softer_than_the_photo_is_sharpened():
    pytest.importorskip("cv2")
    import numpy as np
    from PIL import ImageFilter

    stripes = np.zeros((200, 200, 3), np.uint8)
    stripes[:, ::4] = 200
    photo = Image.fromarray(stripes)
    soft = photo.filter(ImageFilter.GaussianBlur(1.5))
    area = Image.new("L", (200, 200), 0)
    area.paste(255, (40, 40, 160, 160))

    def contrast(img):
        return float(np.asarray(img.convert("L"), dtype=np.float32)[60:140, 60:140].std())

    assert contrast(local_ai.match_sharpness(soft, photo, area)) > contrast(soft)


def fake_network(monkeypatch):
    import upscale

    calls = []

    def enlarge4(img, device):
        calls.append(img.size)
        return img.resize((img.width * 4, img.height * 4))

    monkeypatch.setattr(upscale, "enlarge4", enlarge4)
    monkeypatch.setattr(upscale, "available", lambda: True)
    return calls


def test_a_small_photo_comes_back_bigger_and_a_big_one_at_its_size(monkeypatch):
    pytest.importorskip("torch")
    fake_network(monkeypatch)
    small = Image.open(__import__("io").BytesIO(local_ai.sharpen(Image.new("RGB", (400, 300)))))
    big = Image.open(__import__("io").BytesIO(local_ai.sharpen(Image.new("RGB", (2000, 1500)))))
    assert small.width > 400 and small.height > 300 and small.width / small.height == 400 / 300
    assert big.size == (2000, 1500)


def test_the_network_draws_only_real_enlargements(monkeypatch):
    import upscale

    calls = fake_network(monkeypatch)
    assert upscale.resize(Image.new("RGB", (100, 100)), (110, 110), "cpu").size == (110, 110)
    assert not calls  # barely bigger: plain resizing
    assert upscale.resize(Image.new("RGB", (100, 100)), (300, 300), "cpu").size == (300, 300)
    assert calls == [(100, 100)]


def test_the_network_is_built_from_the_weights_and_tiles_meet():
    torch = pytest.importorskip("torch")
    import numpy as np
    import upscale

    net = upscale._network(_tiny_weights(torch))
    img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (40, 300, 3), dtype=np.uint8))
    whole = net(torch.from_numpy(np.asarray(img, dtype=np.float32) / 255).permute(2, 0, 1)[None])
    whole = (whole[0].clamp(0, 1).permute(1, 2, 0).detach().numpy() * 255).round()
    upscale._model = net
    try:
        tiled = np.asarray(upscale.enlarge4(img, "cpu"), dtype=np.float32)  # 300 px wide: two tiles
    finally:
        upscale._model = None
    assert tiled.shape == whole.shape and np.abs(tiled - whole).max() <= 1


def _tiny_weights(torch):
    g = torch.Generator().manual_seed(0)
    return {
        "body.0.weight": torch.randn(8, 3, 3, 3, generator=g) * 0.1, "body.0.bias": torch.zeros(8),
        "body.1.weight": torch.full((8,), 0.2),
        "body.2.weight": torch.randn(48, 8, 3, 3, generator=g) * 0.1, "body.2.bias": torch.zeros(48),
    }


def test_sharpening_keeps_the_photo_texture():
    import numpy as np

    rng = np.random.default_rng(2)
    photo = Image.fromarray(np.clip(128 + rng.normal(0, 10, (100, 100, 3)), 0, 255).astype(np.uint8))
    smooth = Image.new("RGB", (100, 100), (128, 128, 128))  # what an airbrushing network gives back
    for size in ((100, 100), (200, 200)):
        out = np.asarray(local_ai.keep_texture(smooth.resize(size), photo), dtype=np.float32)
        assert out.std() > 3


def test_a_look_keeps_the_room_s_lines_and_a_character_does_not():
    pytest.importorskip("cv2")
    photo, person = person_photo()
    photo.paste((20, 20, 20), (20, 300, 40, 320))  # something in the room, far from the person
    keep_room = local_ai.lines_image(photo, person, 400, 400, "photo").convert("L")
    new_room = local_ai.lines_image(photo, person, 400, 400, "person").convert("L")
    assert keep_room.crop((10, 290, 50, 330)).getextrema()[1] == 255
    assert new_room.crop((10, 290, 50, 330)).getextrema()[1] == 0
    for lines in (keep_room, new_room):
        assert lines.crop((90, 120, 112, 400)).getextrema()[1] == 0  # the outline is free in both


def test_the_chest_area_is_the_middle_of_the_shirt_never_the_face_hand_sides_or_room(monkeypatch):
    pytest.importorskip("cv2")
    import faces

    photo = Image.new("RGB", (600, 500), (240, 240, 240))
    photo.paste((224, 172, 140), (260, 30, 340, 120))  # the face
    photo.paste((20, 20, 20), (100, 120, 500, 500))  # the shirt
    photo.paste((224, 172, 140), (320, 200, 360, 240))  # a hand in front of it
    photo.paste((40, 40, 50), (420, 130, 470, 230))  # a phone held at the side
    person = Image.new("L", photo.size, 0)
    person.paste(255, (100, 30, 500, 500))
    monkeypatch.setattr(faces, "person_mask", lambda img, grow=0: person.copy())
    area = faces.chest_mask(photo, {"x": 260, "y": 30, "w": 80, "h": 90})
    assert area.getpixel((250, 200)) == 255  # the chest
    assert area.getpixel((300, 80)) == 0  # the face
    assert area.getpixel((340, 220)) == 0  # the hand
    assert area.getpixel((445, 180)) == 0  # the phone at the side
    assert area.getpixel((300, 480)) == 0  # below the chest
    assert area.getpixel((50, 200)) == 0  # the room


def test_the_print_on_the_shirt_comes_back_while_the_chest_changes(card, monkeypatch):
    pytest.importorskip("cv2")
    card("NVIDIA GeForce GTX 1650", 4.0)
    photo, _ = person_photo()
    for x in range(172, 228, 8):  # letters, not one block
        photo.paste((20, 20, 20), (x, 200, x + 3, 215))
    monkeypatch.setattr(local_ai, "_inpaint", lambda: (FillPipe(), True))
    monkeypatch.setenv("LOCAL_REFINE", "0")
    mask = masked((400, 400), (100, 150, 300, 300))
    out = Image.open(io.BytesIO(local_ai.edit("muscular chest", photo, mask, 0.55, keep_print=True)))
    assert out.getpixel((140, 260)) != photo.getpixel((140, 260))  # the chest changed
    for xy in ((174, 205), (180, 210), (198, 207), (224, 212)):  # the letters and the gaps between them
        assert sum(abs(a - b) for a, b in zip(out.getpixel(xy), photo.getpixel(xy))) < 30
    plain = Image.open(io.BytesIO(local_ai.edit("muscular chest", photo, mask, 0.55)))
    assert plain.getpixel((198, 207)) != photo.getpixel((198, 207))  # without it the print is drawn over


def test_a_new_face_is_drawn_over_lightly_close_up_and_only_there(card, monkeypatch):
    pytest.importorskip("cv2")
    import faceswap

    card("NVIDIA GeForce GTX 1650", 4.0)
    photo = Image.new("RGB", (800, 600), (10, 120, 40))
    swapped = photo.copy()
    swapped.paste((200, 150, 120), (350, 200, 450, 320))
    area = Image.new("L", photo.size, 0)
    area.paste(255, (350, 200, 450, 320))
    monkeypatch.setattr(faceswap, "available", lambda: True)
    monkeypatch.setattr(faceswap, "missing", lambda: [])
    monkeypatch.setattr(faceswap, "swap", lambda *a, **k: (swapped.copy(), area.copy()))
    pipe = FillPipe()
    monkeypatch.setattr(local_ai, "_inpaint", lambda: (pipe, True))
    out = Image.open(io.BytesIO(local_ai.swap(photo, Image.new("RGB", (50, 50)))))
    assert pipe.strengths == [local_ai.SWAP_BLEND]
    # Only the edge is drawn over; the middle of the face (who it is) is kept.
    assert out.getpixel((353, 260)) != swapped.getpixel((353, 260))
    assert out.getpixel((400, 260)) == swapped.getpixel((400, 260))
    for far in ((10, 10), (790, 590), (200, 260), (600, 260)):
        assert out.getpixel(far) == photo.getpixel(far)
    # A face put on as it is: nothing drawn by a model.
    monkeypatch.setattr(faceswap, "paste", lambda *a, **k: (swapped.copy(), area.copy()))
    out = Image.open(io.BytesIO(local_ai.swap(photo, Image.new("RGB", (50, 50)), mode="paste")))
    assert len(pipe.strengths) == 1 and out.getpixel((400, 260)) == swapped.getpixel((400, 260))
    monkeypatch.setenv("LOCAL_SWAP_BLEND", "0")
    out = Image.open(io.BytesIO(local_ai.swap(photo, Image.new("RGB", (50, 50)))))
    assert len(pipe.strengths) == 1 and out.getpixel((400, 260)) == swapped.getpixel((400, 260))
    # "Yüzlerini değiştir": the two faces of one photo trade places, each taken as it was.
    calls = []
    def record(picture, face, enlarge, everyone, to, take, **_):
        calls.append((picture.size, face.getpixel((0, 0)), to, take))
        return picture.copy(), area.copy()
    monkeypatch.setattr(faceswap, "swap", record)
    local_ai.swap(photo, None, both=True)
    assert [(to, take) for *_, to, take in calls] == [("right", "left"), ("left", "right")]
    assert all(face == photo.getpixel((0, 0)) for _, face, *_ in calls)


class FaceIdPipe(FillPipe):
    """A fill-in pipeline that takes the face-identity adapter (or can't, with `missing`)."""

    def __init__(self, missing=False):
        super().__init__()
        from types import SimpleNamespace

        torch = pytest.importorskip("torch")
        self.unet = SimpleNamespace(dtype=torch.float32)
        self.missing, self.loaded, self.identities = missing, False, []
        self.colours = []  # what each drawing with the adapter paints (else white)
        self.controls = []

    def load_ip_adapter(self, *a, **k):
        if self.missing:
            raise OSError("not downloaded")
        self.loaded = True

    def set_ip_adapter_scale(self, scale):
        pass

    def unload_ip_adapter(self):
        self.loaded = False

    def __call__(self, image, width, height, prompt, **kw):
        embeds = kw.get("ip_adapter_image_embeds")
        assert (embeds is not None) == self.loaded  # given exactly while the adapter is in
        self.identities.append(None if embeds is None else embeds[0].numpy())
        self.controls.append(kw.get("control_image"))
        out = super().__call__(image, width, height, prompt, **kw)
        if embeds is not None and self.colours:
            out.images[0] = Image.new("RGB", (width, height), self.colours.pop(0))
        return out


def test_hair_from_a_hair_photo_is_kept_while_the_head_round_it_is_drawn_again(card, monkeypatch):
    np = pytest.importorskip("numpy")
    import faceswap

    card("NVIDIA GeForce GTX 1650", 4.0)
    photo = Image.new("RGB", (300, 300), (10, 120, 40))
    area = Image.new("L", photo.size, 0)
    area.paste(255, (100, 50, 200, 250))
    hair = Image.new("L", photo.size, 0)
    hair.paste(255, (110, 55, 190, 100))
    head = faceswap.Head(np.ones(512, np.float32), area, Image.new("L", photo.size, 0), None)
    painted = []

    def fill(prompt, rgb, mask, *a, **k):
        painted.append(np.asarray(mask.getchannel("A")) < 128)  # transparent = drawn
        return rgb, rgb

    monkeypatch.setattr(local_ai, "_inpaint", lambda: (object(), True))
    monkeypatch.setattr(local_ai, "_face_id_on", lambda pipe: True)
    monkeypatch.setattr(local_ai, "_face_id_off", lambda pipe: None)
    monkeypatch.setattr(local_ai, "_checked", lambda make, drawn=None: make())
    monkeypatch.setattr(local_ai, "_fill", fill)
    monkeypatch.setattr(faceswap, "likeness", lambda *a: 0.5)
    assert local_ai._redraw_heads(photo, [head], kept=[hair]) is not None
    assert painted[0][150, 150] and not painted[0][70, 150]  # the face drawn, the kept hair not
    assert not painted[0][10, 10]  # nor anything outside the head

    # Through the swap: the hair photo's hair is put on the head before it is drawn again.
    monkeypatch.setattr(faceswap, "available", lambda: True)
    monkeypatch.setattr(faceswap, "missing", lambda: [])
    monkeypatch.setattr(faceswap, "swap", lambda picture, *a, **k: (picture.copy(), area.copy()))
    monkeypatch.setattr(faceswap, "advise", lambda *a: [])
    monkeypatch.setattr(faceswap, "glasses", lambda *a: None)
    monkeypatch.setattr(faceswap, "heads", lambda *a: [head])
    given = []
    monkeypatch.setattr(local_ai, "_redraw_heads", lambda pic, heads, words, glasses, kept=None, **k: given.append(kept))
    with_hair = Image.new("RGB", (60, 60))
    monkeypatch.setattr(faceswap, "hair_in", lambda img, long=False: "their hair" if img is with_hair else None)
    monkeypatch.setattr(faceswap, "put_hair", lambda pic, ph, got, h: (pic, h, hair) if got == "their hair" else None)
    monkeypatch.setattr(faceswap, "old_face_kps", lambda pic, h: None)  # no pose to compare: put on
    monkeypatch.setenv("LOCAL_SWAP_BLEND", "1")
    local_ai.swap(photo, Image.new("RGB", (50, 50)), hair_photo=with_hair)
    assert given[-1] == [hair]
    local_ai.swap(photo, with_hair)  # without a hair photo: the hair of the face's own photo
    assert given[-1] == [hair]
    monkeypatch.setenv("LOCAL_OWN_HAIR", "0")
    local_ai.swap(photo, with_hair)
    assert given[-1] is None  # turned off: the model draws it
    monkeypatch.delenv("LOCAL_OWN_HAIR")
    local_ai.swap(photo, Image.new("RGB", (50, 50)), hair_photo=Image.new("RGB", (60, 60)))  # no hair found in it
    assert given[-1] is None and any("Saç fotoğrafında saç bulunamadı" in a for a in local_ai.advice)


def test_with_keep_hair_the_photos_own_hair_is_kept_and_no_hair_photo_is_used(card, monkeypatch):
    np = pytest.importorskip("numpy")
    import faceswap

    card("NVIDIA GeForce GTX 1650", 4.0)
    photo = Image.new("RGB", (300, 300), (10, 120, 40))
    area = Image.new("L", photo.size, 0)
    area.paste(255, (100, 50, 200, 250))
    own = Image.new("L", photo.size, 0)
    own.paste(255, (110, 55, 190, 100))
    head = faceswap.Head(np.ones(512, np.float32), area, Image.new("L", photo.size, 0), None)
    smaller = head._replace(area=own)
    monkeypatch.setattr(local_ai, "_inpaint", lambda: (object(), True))
    monkeypatch.setattr(local_ai, "_checked", lambda make, drawn=None: make())
    monkeypatch.setattr(local_ai, "_fill", lambda prompt, rgb, mask, *a, **k: (rgb, rgb))
    monkeypatch.setattr(faceswap, "available", lambda: True)
    monkeypatch.setattr(faceswap, "missing", lambda: [])
    monkeypatch.setattr(faceswap, "swap", lambda picture, *a, **k: (picture.copy(), area.copy()))
    monkeypatch.setattr(faceswap, "advise", lambda *a: [])
    monkeypatch.setattr(faceswap, "glasses", lambda *a: None)
    monkeypatch.setattr(faceswap, "heads", lambda *a: [head])
    monkeypatch.setattr(faceswap, "hair_in", lambda *a, **k: pytest.fail("the face photo's hair read"))
    monkeypatch.setattr(faceswap, "put_hair", lambda *a: pytest.fail("other hair put on"))
    monkeypatch.setattr(faceswap, "keep_photo_hair", lambda pic, h: (smaller, own, own) if pic is not None else None)
    given = []
    monkeypatch.setattr(local_ai, "_redraw_heads", lambda pic, heads, words, glasses, kept=None, **k: given.append((heads, kept)))
    monkeypatch.setenv("LOCAL_SWAP_BLEND", "1")
    local_ai.swap(photo, Image.new("RGB", (50, 50)), hair_photo=Image.new("RGB", (60, 60)), keep_hair=True)
    heads, kept = given[-1]
    assert kept == [own] and heads[0].area is own  # the photo's hair kept, the head cut to the face
    assert local_ai.checks.get("kept_hair") is True
    monkeypatch.setattr(faceswap, "keep_photo_hair", lambda pic, h: None)  # no hair in the photo
    local_ai.swap(photo, Image.new("RGB", (50, 50)), keep_hair=True)
    assert given[-1][1] == [None] and any("Fotoğraftaki saç bulunamadı" in a for a in local_ai.advice)


def test_the_look_asked_for_is_added_after_the_fixed_prompt_and_never_replaces_it():
    told = local_ai.look_prompt(local_ai.REDRAW_PROMPT, " natural  skin texture, ", ", short curly black hair", True,
                                ", mouth open")
    assert told.startswith(local_ai.REDRAW_PROMPT)  # the fixed part leads
    for words in ("natural skin texture", "short curly black hair", "wearing eyeglasses", "mouth open"):
        assert words in told
    assert told.index("natural skin texture") < told.index("short curly") < told.index("mouth open")
    assert local_ai.look_prompt(local_ai.HEAD_PROMPT) == local_ai.HEAD_PROMPT  # nothing asked: as before


def test_the_look_asked_for_reaches_each_model_drawing_of_the_swap_but_not_paste(card, monkeypatch):
    np = pytest.importorskip("numpy")
    import faceswap

    card("NVIDIA GeForce GTX 1650", 4.0)
    photo = Image.new("RGB", (300, 300), (10, 120, 40))
    area = Image.new("L", photo.size, 0)
    area.paste(255, (100, 50, 200, 250))
    hair = Image.new("L", photo.size, 0)
    hair.paste(255, (110, 55, 190, 100))
    head = faceswap.Head(np.ones(512, np.float32), area, Image.new("L", photo.size, 0), None)
    prompts = []

    def fill(prompt, rgb, mask, *a, **k):
        prompts.append(prompt)
        return rgb, rgb

    monkeypatch.setattr(local_ai, "_inpaint", lambda: (object(), True))
    monkeypatch.setattr(local_ai, "_face_id_on", lambda pipe: True)
    monkeypatch.setattr(local_ai, "_face_id_off", lambda pipe: None)
    monkeypatch.setattr(local_ai, "_checked", lambda make, drawn=None: make())
    monkeypatch.setattr(local_ai, "_fill", fill)
    monkeypatch.setattr(faceswap, "likeness", lambda *a: 0.5)
    # The head's own hair kept: the hair is not described (the words would fight it).
    used = []
    local_ai._redraw_heads(photo, [head], ", short curly black hair", kept=[hair], wanted="soft light", used=used)
    assert "soft light" in prompts[-1] and "curly" not in prompts[-1] and used == [prompts[-1]]
    local_ai._redraw_heads(photo, [head], ", short curly black hair", wanted="soft light")
    assert "soft light" in prompts[-1] and "curly" in prompts[-1]  # drawn by the model: described

    # Through the swap: given once, in English already (local_worker translates it).
    monkeypatch.setattr(local_ai, "english", lambda text: pytest.fail("translated again in swap"))
    monkeypatch.setattr(faceswap, "available", lambda: True)
    monkeypatch.setattr(faceswap, "missing", lambda: [])
    monkeypatch.setattr(faceswap, "swap", lambda picture, *a, **k: (picture.copy(), area.copy()))
    monkeypatch.setattr(faceswap, "paste", lambda picture, *a, **k: (picture.copy(), area.copy()))
    monkeypatch.setattr(faceswap, "advise", lambda *a: [])
    monkeypatch.setattr(faceswap, "glasses", lambda *a: None)
    monkeypatch.setattr(faceswap, "heads", lambda *a: [head])
    monkeypatch.setattr(faceswap, "hair_in", lambda *a, **k: None)
    monkeypatch.setattr(faceswap, "occluders", lambda rgb, a: None)
    monkeypatch.setattr(faceswap, "unload", lambda: None)
    monkeypatch.setattr(faceswap, "settle_keeping", lambda again, final, last, pic, heads: (final, 0.5, 0.5))
    monkeypatch.setattr(faceswap, "verdict", lambda *a: None)
    monkeypatch.setattr(local_ai, "_mouth_check", lambda *a: None)
    edges = []
    monkeypatch.setattr(local_ai, "_blend_face", lambda pic, a, prompt="", **k: edges.append(prompt) or pic)
    monkeypatch.setenv("LOCAL_SWAP_BLEND", "1")
    used = []
    local_ai.swap(photo, Image.new("RGB", (50, 50)), edit_prompt="natural skin texture", used=used)
    assert len(used) == 2 and all("natural skin texture" in u for u in used)
    assert used[0].startswith(local_ai.REDRAW_PROMPT) and used[1].startswith(local_ai.SWAP_PROMPT)
    assert local_ai.checks["mode"] == "swap" and local_ai.checks["redrawn"] is True and local_ai.checks["faces"] == 1
    used, edges[:] = [], []
    local_ai.swap(photo, Image.new("RGB", (50, 50)), mode="paste", edit_prompt="natural skin texture", used=used)
    assert used == [] and edges == []  # paste draws nothing: the words are not used
    assert local_ai.checks == {"mode": "paste"}  # nothing of the last swap is left
    # The head not drawn again (no identity adapter): said as before, the words still reach the edge.
    monkeypatch.setattr(local_ai, "_face_id_on", lambda pipe: False)
    used = []
    local_ai.swap(photo, Image.new("RGB", (50, 50)), edit_prompt="natural skin texture", used=used)
    assert any("IP-Adapter FaceID" in a for a in local_ai.advice)
    assert local_ai.checks["redrawn"] is False and "faces" not in local_ai.checks  # told to the brain
    assert len(used) == 1 and used[0].startswith(local_ai.SWAP_PROMPT)
    # Nothing drawn at all: the words are said not to have been used.
    monkeypatch.setenv("LOCAL_SWAP_BLEND", "0")
    used = []
    local_ai.swap(photo, Image.new("RGB", (50, 50)), edit_prompt="natural skin texture", used=used)
    assert used == [] and any("kullanılamadı" in a for a in local_ai.advice)


def test_a_swapped_head_is_drawn_again_as_the_person_then_swapped_once_more(card, monkeypatch):
    pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    import faces
    import faceswap

    card("NVIDIA GeForce GTX 1650", 4.0)
    monkeypatch.setenv("LOCAL_REFINE", "0")
    photo = Image.new("RGB", (800, 600), (10, 120, 40))
    swapped = photo.copy()
    swapped.paste((200, 150, 120), (350, 200, 450, 320))
    area = Image.new("L", photo.size, 0)
    area.paste(255, (350, 200, 450, 320))
    head = Image.new("L", photo.size, 0)
    head.paste(255, (320, 120, 480, 340))
    who = np.linspace(-1, 1, 512).astype(np.float32)
    passes = []

    def swap(picture, face, enlarge, everyone, to, take, **k):
        passes.append(k.get("passes"))
        return picture.copy() if k.get("passes") else swapped.copy(), area.copy()

    monkeypatch.setattr(faceswap, "available", lambda: True)
    monkeypatch.setattr(faceswap, "missing", lambda: [])
    monkeypatch.setattr(faceswap, "swap", swap)
    points = [(330 + 5 * i, 200 + (i % 7) * 15) for i in range(68)]
    monkeypatch.setattr(faceswap, "heads", lambda *a: [faceswap.Head(who, head.copy(), area.copy(), points)])
    monkeypatch.setattr(faceswap, "expression", lambda p: ", mouth open, talking" if p is points else "")
    monkeypatch.setattr(faces, "person_mask", lambda img, grow=0: Image.new("L", img.size, 255))
    monkeypatch.setattr(local_ai, "_with_lines", lambda pipe: None)
    monkeypatch.setattr(local_ai, "_with_pose", lambda pipe: pipe)
    # Two drawings (the balanced speed); the first is more alike and kept.
    blue, red = (40, 40, 230), (230, 40, 40)
    monkeypatch.setattr(faceswap, "likeness", lambda img, w, a: 0.6 if img.getpixel((400, 160))[2] > 150 else 0.3)
    # Two drawings, the most alike kept: the balanced speed's tries, asked for here (a face
    # swap at the balanced choice is otherwise drawn at SWAP_SPEED's, one try).
    monkeypatch.setattr(local_ai, "speed_override", "balanced")
    for missing in (False, True):
        monkeypatch.setattr(local_ai, "_face_id_missing", False)
        pipe = FaceIdPipe(missing)
        pipe.colours = [blue, red]
        monkeypatch.setattr(local_ai, "_inpaint", lambda: (pipe, True))
        passes.clear()
        out = Image.open(io.BytesIO(local_ai.swap(photo, Image.new("RGB", (50, 50)))))
        if missing:  # no adapter: as before, the swapper's face with its edge drawn over
            assert passes == [None] and pipe.strengths == [local_ai.SWAP_BLEND]
            continue
        # The head drawn with the person's identity (none for the unconditioned half), then
        # swapped once more, and the edge drawn over without the adapter.
        assert pipe.strengths == [local_ai.REDRAW_STRENGTH] * 2 + [local_ai.SWAP_BLEND]
        # Counted (local_ai.timing): the adapter is loaded once to see it can be had, and
        # stays in for both drawings; the head drawing is one of the steps timed.
        assert local_ai.timing["adapter_loads"] == 1 and local_ai.timing["ok"]
        assert "3_head_drawn" in [s["stage"] for s in local_ai.timing["stages"]]
        given = pipe.identities[0]
        assert not given[0].any() and np.allclose(given[1].ravel(), who)
        assert pipe.identities[2] is None and not pipe.loaded
        # Drawn in the old face's pose and expression: its points, and in words.
        assert pipe.controls[0] is not None and pipe.controls[0].getbbox() is not None
        assert "mouth open" in pipe.prompts[0] and "mouth open" not in pipe.prompts[2]
        r, g, b = out.getpixel((400, 160))
        assert b > r + 60  # the more alike drawing
        assert passes == [None, 1]
        assert out.getpixel((330, 130)) != photo.getpixel((330, 130))  # the hair above the face is new
        for far in ((10, 10), (790, 590), (200, 260), (600, 260)):
            assert out.getpixel(far) == photo.getpixel(far)
        assert all("eyeglasses" in n for n in pipe.negatives[:2])  # no glasses: none drawn
    # The old face wore glasses, the person does not: they are taken off first. The person's
    # own glasses are drawn on them.
    lenses = Image.new("L", photo.size, 0)
    lenses.paste(255, (360, 230, 440, 250))
    for wears in (False, True):
        monkeypatch.setattr(faceswap, "glasses", lambda img, place, w=wears: lenses if w or img.size == photo.size else None)
        monkeypatch.setattr(local_ai, "_face_id_missing", False)
        pipe = FaceIdPipe()
        monkeypatch.setattr(local_ai, "_inpaint", lambda: (pipe, True))
        local_ai.swap(photo, Image.new("RGB", (50, 50)))
        if wears:
            assert local_ai.GLASSES_PROMPT not in pipe.prompts and "wearing eyeglasses" in pipe.prompts[0]
            assert "eyeglasses" not in pipe.negatives[0]
        else:
            assert pipe.prompts[0] == local_ai.GLASSES_PROMPT and pipe.strengths[0] == 1.0
            assert pipe.strengths[1:3] == [local_ai.REDRAW_STRENGTH] * 2


def test_the_fast_speed_draws_in_fewer_steps_smaller_and_once(card, monkeypatch):
    card("NVIDIA GeForce GTX 1650", 4.0)
    monkeypatch.delenv("LOCAL_INPAINT_STEPS", raising=False)
    calls = {}

    for name in ("balanced", "fast", "quality"):
        pipe = FillPipe()
        steps, sizes = [], []
        real = pipe.__call__
        def call(image, width, height, prompt, _real=real, **kw):
            steps.append(kw.get("num_inference_steps"))
            sizes.append(max(width, height))
            return _real(image, width, height, prompt, **kw)
        monkeypatch.setattr(local_ai, "_inpaint", lambda p=call: (p, True))
        local_ai.set_speed(name)
        local_ai.edit("muscular arms", Image.new("RGB", (800, 600), (10, 120, 40)), masked((800, 600), (100, 100, 700, 500)))
        calls[name] = (steps, sizes)
    (b_steps, b_sizes), (f_steps, f_sizes), (q_steps, _) = calls["balanced"], calls["fast"], calls["quality"]
    assert f_steps[0] < b_steps[0] < q_steps[0]
    assert max(f_sizes) < max(b_sizes)
    assert len(f_steps) < len(b_steps)  # no last light pass
    with pytest.raises(ValueError):
        local_ai.set_speed("turbo")
    assert local_ai.speed() == "quality"  # the choice is kept


def test_a_new_expression_is_drawn_in_the_face_only_with_its_own_identity_and_its_outline(card, monkeypatch):
    pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    import faces
    import faceswap

    card("NVIDIA GeForce GTX 1650", 4.0)
    photo = Image.new("RGB", (800, 600), (10, 120, 40))
    photo.paste((60, 40, 20), (320, 100, 480, 190))  # the hair, above the face
    photo.paste((200, 150, 120), (330, 190, 470, 340))  # the face
    head = Image.new("L", photo.size, 0)
    head.paste(255, (310, 90, 490, 350))  # the head: hair and face
    who = np.linspace(-1, 1, 512).astype(np.float32)
    # 68 points round the face: the jaw along its sides and chin, the rest inside it.
    points = [(335 + i * 8, 200 + min(i, 16 - i) * 15) for i in range(17)] + [(360 + (i % 10) * 9, 210 + (i // 10) * 25) for i in range(51)]
    swaps, drawn_with = [], []

    def swap(picture, face, enlarge, everyone, to, take, **k):
        swaps.append((face.size, to, take, k.get("passes")))
        return picture.copy(), Image.new("L", picture.size, 0)

    monkeypatch.setattr(faceswap, "available", lambda: True)
    monkeypatch.setattr(faceswap, "missing", lambda: [])
    monkeypatch.setattr(faceswap, "swap", swap)
    monkeypatch.setattr(faceswap, "heads", lambda *a: [faceswap.Head(who, head.copy(), head.copy(), points)])
    monkeypatch.setattr(faceswap, "occluders", lambda *a: None)
    monkeypatch.setattr(faceswap, "pose_image", lambda pts, box, size: drawn_with.append(len(pts)) or Image.new("RGB", size, (255, 255, 255)))
    monkeypatch.setattr(faces, "person_mask", lambda img, grow=0: Image.new("L", img.size, 255))
    monkeypatch.setattr(local_ai, "_with_lines", lambda pipe: None)
    monkeypatch.setattr(local_ai, "_with_pose", lambda pipe: pipe)
    monkeypatch.setattr(local_ai, "_face_id_missing", False)
    alike = [0.3]
    monkeypatch.setattr(faceswap, "likeness", lambda img, w, a: alike[0])
    pipe = FaceIdPipe()
    monkeypatch.setattr(local_ai, "_inpaint", lambda: (pipe, True))
    monkeypatch.setattr(local_ai, "EXPRESSION_POSE_MIN", 150)  # this face counts as big
    out = Image.open(io.BytesIO(local_ai.express(photo, "surprised", "right")))
    # Drawn with the face's own identity, the expression in words, held by its outline only
    # (not its eyes and mouth, which make the old expression).
    assert local_ai.EXPRESSIONS["surprised"] in pipe.prompts[0]
    assert np.allclose(pipe.identities[0][1].ravel(), who)
    assert drawn_with and drawn_with[0] == len(faceswap.OUTLINE) < len(points)
    # Not alike enough: swapped once with the person's own photo, the same face taken and changed.
    assert swaps == [(photo.size, "right", "right", 1)]
    assert out.getpixel((400, 260)) != photo.getpixel((400, 260))  # the face is new
    assert out.getpixel((400, 110)) == photo.getpixel((400, 110))  # the hair is not drawn again
    assert out.getpixel((10, 10)) == photo.getpixel((10, 10))
    # Alike as drawn: kept, not swapped (the swap flattens the new expression).
    alike[0], swaps[:] = 0.7, []
    local_ai.express(photo, "surprised", "right")
    assert swaps == []
    # A small face (a whole-body photo): drawn without the outline, whose dots it would show.
    monkeypatch.setattr(local_ai, "EXPRESSION_POSE_MIN", 1000)
    drawn_with[:] = []
    local_ai.express(photo, "surprised", "right")
    assert drawn_with == []
    with pytest.raises(local_ai.Blocked):
        local_ai.express(photo, "evil")


def test_a_feathered_area_stays_inside_and_fades_out_gradually():
    import numpy as np
    from PIL import ImageDraw

    area = Image.new("L", (200, 200), 0)
    ImageDraw.Draw(area).ellipse((40, 40, 160, 160), fill=255)
    soft = np.asarray(local_ai.feathered(area, 0.06))
    hard = np.asarray(area)
    assert (soft[hard == 0] < 8).all()  # nothing outside the area
    assert soft[100, 100] == 255  # the middle kept
    across = soft[100, 40:100]
    assert ((across > 20) & (across < 235)).sum() >= 4  # a fade, not a step


def test_a_head_not_drawn_again_is_said_under_the_result(monkeypatch):
    """When the redraw step fails, the rough swap is kept and the user is told why."""
    class Head:
        area = Image.new("L", (8, 8), 255)
        points = None
        who = None

    monkeypatch.setattr(local_ai, "_inpaint", lambda: (object(), True))
    monkeypatch.setattr(local_ai, "_face_id_on", lambda pipe: True)
    monkeypatch.setattr(local_ai, "_face_id_off", lambda pipe: None)
    monkeypatch.setattr(local_ai, "_note", lambda line: None)

    def fail(make, drawn=None):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(local_ai, "_checked", fail)
    monkeypatch.setattr(local_ai, "advice", [])
    assert local_ai._redraw_heads(picture(10), [Head()]) is None
    assert any("out of memory" in a for a in local_ai.advice)


def test_running_out_of_memory_draws_again_smaller_then_says_so(card, monkeypatch):
    card("NVIDIA GeForce GTX 1650", 4.0)
    monkeypatch.setattr(local_ai, "_side_cap", None)
    monkeypatch.setattr(local_ai, "_tight", 0)
    monkeypatch.setattr(local_ai, "device", lambda: "cuda")
    monkeypatch.setattr(local_ai, "_note", lambda line: None)
    first = local_ai.work_side()
    tries = []

    def make():
        tries.append((local_ai.work_side(), local_ai._tight))
        if len(tries) <= local_ai.TIGHT_STEPS:
            raise RuntimeError("CUDA out of memory. Tried to allocate 20.00 MiB")
        return picture(200)

    assert local_ai._checked(make) is not None
    # First the model sits tighter on the card, the picture as large as before...
    assert [side for side, _ in tries[:local_ai.TIGHT_STEPS + 1]] == [first] * (local_ai.TIGHT_STEPS + 1)
    assert [t for _, t in tries] == sorted(t for _, t in tries) and tries[-1][1] > tries[0][1]

    monkeypatch.setattr(local_ai, "_tight", local_ai.TIGHT_STEPS)
    sides = []

    def make_small():
        sides.append(local_ai.work_side())
        if len(sides) == 1:
            raise RuntimeError("CUDA out of memory. Tried to allocate 20.00 MiB")
        return picture(200)

    assert local_ai._checked(make_small) is not None
    assert sides[1] < first  # ...and only then drawn again at a smaller size
    assert local_ai.work_side() == sides[1]  # and kept smaller for the next pictures

    monkeypatch.setattr(local_ai, "_side_cap", None)

    def never():
        raise RuntimeError("CUDA out of memory")

    with pytest.raises(RuntimeError, match="belleği yetmedi"):
        local_ai._checked(never)

    def broken():
        raise ValueError("a broken file")

    with pytest.raises(ValueError):  # other failures are not taken for memory
        local_ai._checked(broken)


def test_memory_held_by_the_failed_drawing_is_let_go_before_drawing_again(card, monkeypatch):
    import gc
    import weakref

    card("NVIDIA GeForce GTX 1650", 4.0)
    monkeypatch.setattr(local_ai, "_side_cap", None)
    monkeypatch.setattr(local_ai, "_tight", 0)
    monkeypatch.setattr(local_ai, "_note", lambda line: None)

    class Model:  # stands for the pipeline and its working memory on the card
        pass

    held = []

    def draw():
        model = Model()
        held.append(weakref.ref(model))
        raise RuntimeError("CUDA out of memory. Tried to allocate 58.00 MiB")

    alive = []

    def make():
        if not held:
            draw()
        gc.collect()  # what unload() does
        alive.append(held[0]() is not None)
        return picture(200)

    assert local_ai._checked(make) is not None
    assert alive == [False]  # the failed drawing's model was freed before the retry


def test_a_card_that_ran_out_keeps_less_of_the_model_on_it(card, monkeypatch):
    card("NVIDIA GeForce GTX 1650", 4.0)
    calls = []

    class Pipe:
        components = {}

        def to(self, dev):
            calls.append("whole")

        def enable_model_cpu_offload(self):
            calls.append("running part")

        def enable_sequential_cpu_offload(self):
            calls.append("streamed")

    monkeypatch.setattr(local_ai, "_ease", lambda pipe: None)
    monkeypatch.setattr(local_ai, "vae_in_full_precision", lambda pipe: None)
    for tight in range(local_ai.TIGHT_STEPS + 1):
        monkeypatch.setattr(local_ai, "_tight", tight)
        local_ai._place(Pipe(), "cuda", False)
    assert calls == ["whole", "running part", "streamed"]  # a small model fits whole until then


def test_a_new_picture_on_a_small_card_is_drawn_small_and_enlarged(card, monkeypatch):
    import upscale

    monkeypatch.setattr(upscale, "available", lambda: True)
    card("NVIDIA GeForce GTX 1650", 4.0)
    small, enlarged = local_ai.generate_side()
    card("NVIDIA GeForce RTX 4090", 24.0)
    monkeypatch.setattr(local_ai, "gen_model", lambda: "some/full-model")
    monkeypatch.setattr(local_ai, "_is_turbo", lambda model: False)
    big, not_enlarged = local_ai.generate_side()
    assert small < big and enlarged and not not_enlarged


def test_super_fast_draws_smaller_than_fast(card, monkeypatch):
    card("NVIDIA GeForce GTX 1650", 4.0)
    sides = {}
    for name in ("superfast", "fast", "balanced"):
        monkeypatch.setattr(local_ai, "speed_override", name)
        sides[name] = local_ai.work_side(), local_ai.edit_side()
    for n in (0, 1):  # a painted area and a whole-picture edit alike
        assert sides["superfast"][n] < sides["fast"][n] <= sides["balanced"][n]


def test_models_are_let_go_after_a_request_only_when_memory_runs_low(monkeypatch):
    import faceswap

    gone = []
    monkeypatch.setattr(local_ai, "unload", lambda: gone.append("models"))
    monkeypatch.setattr(faceswap, "unload", lambda: gone.append("faces"))
    monkeypatch.setattr(local_ai, "_note", lambda line: None)
    monkeypatch.setattr(local_ai, "_pipes", {"inpaint": object()})
    monkeypatch.setattr(local_ai, "free_ram_gb", lambda: 6.0)
    local_ai.after_request()
    assert gone == []
    monkeypatch.setattr(local_ai, "free_ram_gb", lambda: 0.8)
    local_ai.after_request()
    assert gone == ["models", "faces"]


def test_the_log_tells_the_graphics_cards_memory_and_its_peak_on_a_card(monkeypatch):
    import sys
    import types

    calls = []
    cuda = types.SimpleNamespace(mem_get_info=lambda: (1 * 2**30, 4 * 2**30), max_memory_allocated=lambda: 3 * 2**30,
                                 reset_peak_memory_stats=lambda: calls.append("reset"))
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))
    monkeypatch.setattr(local_ai, "free_ram_gb", lambda: 2.0)
    monkeypatch.setattr(local_ai, "_device", "cpu")
    assert "graphics card" not in local_ai.memory()
    monkeypatch.setattr(local_ai, "_device", "cuda")
    text = local_ai.memory()
    assert "RAM 2.0" in text and "free 1.0 of 4.0" in text and "peak 3.0" in text
    assert calls == ["reset"]  # each peak is since the last line


def test_a_small_card_pauses_between_steps_and_a_big_one_does_not(card):
    card("NVIDIA GeForce GTX 1650", 4.0)
    assert local_ai._pause() > 0 and "callback_on_step_end" in local_ai._progress(object())
    card("NVIDIA GeForce RTX 4090", 24.0)
    assert local_ai._pause() == 0


def test_a_grown_log_is_set_aside_and_a_small_one_kept(tmp_path):
    import logs

    big, small = tmp_path / "launch.log", tmp_path / "local-ai-worker.log"
    big.write_bytes(b"x" * 2000)
    small.write_bytes(b"y" * 10)
    logs.rotate(str(big), limit=1000)
    logs.rotate(str(small), limit=1000)
    logs.rotate(str(tmp_path / "none.log"), limit=1000)  # no log yet: nothing happens
    assert not big.exists() and (tmp_path / "launch.1.log").stat().st_size == 2000
    assert small.read_bytes() == b"y" * 10


def test_small_cards_keep_sdpa_and_slice_only_the_vae(card):
    card("NVIDIA GeForce GTX 1650", 4.0)
    calls = []

    class Pipe:
        def disable_attention_slicing(self):
            calls.append("disable_attention")

        def enable_attention_slicing(self):
            calls.append("enable_attention")

        def enable_vae_slicing(self):
            calls.append("vae_slicing")

        def enable_vae_tiling(self):
            calls.append("vae_tiling")

    local_ai._ease(Pipe())
    assert calls == ["disable_attention", "vae_slicing"]


def test_the_face_identity_adapters_attention_is_kept_when_a_controlnet_loads(card):
    # A user's log: the pose ControlNet loaded while the adapter was in, slicing was "turned
    # off" over it, and the head could not be drawn ("'tuple' object has no attribute 'shape'").
    card("NVIDIA GeForce GTX 1650", 4.0)
    calls = []

    class IPAdapterAttnProcessor2_0:
        pass

    class SlicedAttnProcessor:
        pass

    class Pipe:
        def __init__(self, processor):
            self.unet = types.SimpleNamespace(attn_processors={"a": processor(), "b": processor()})

        def disable_attention_slicing(self):
            calls.append("disable_attention")

        def enable_vae_slicing(self):
            calls.append("vae_slicing")

    local_ai._ease(Pipe(IPAdapterAttnProcessor2_0))
    assert "disable_attention" not in calls
    local_ai._ease(Pipe(SlicedAttnProcessor))
    assert "disable_attention" in calls


def test_a_full_page_file_is_refused_only_when_the_disk_has_no_room_for_it_to_grow(monkeypatch):
    from types import SimpleNamespace

    gone = []
    monkeypatch.setattr(local_ai, "unload", lambda: gone.append("models"))
    monkeypatch.setattr(local_ai, "_unload_helpers", lambda: None)
    monkeypatch.setattr(local_ai, "_note", lambda line: None)
    monkeypatch.setattr(local_ai, "free_ram_gb", lambda: 6.0)
    monkeypatch.setattr(local_ai, "free_commit_gb", lambda: 0.5)
    disk = {"free": 40 * 1024**3}
    monkeypatch.setattr(local_ai.shutil, "disk_usage", lambda path: SimpleNamespace(**disk))
    local_ai.before_request()  # Windows makes the page file bigger by itself
    assert gone == []
    disk["free"] = 0.5 * 1024**3
    with pytest.raises(RuntimeError, match="sanal belleği"):
        local_ai.before_request()
    assert gone == ["models"]


def test_an_empty_translation_is_not_remembered(monkeypatch):
    import contextlib
    import sys
    from types import SimpleNamespace

    said = ["", "a cat with sunglasses"]

    class Tok:
        def __call__(self, texts, **_):
            return {"texts": texts}

        def decode(self, out, **_):
            return said.pop(0)

    monkeypatch.setattr(local_ai, "_translations", {})
    monkeypatch.setattr(local_ai, "_load_translator", lambda: (Tok(), SimpleNamespace(generate=lambda texts, **_: texts)))
    monkeypatch.setattr(local_ai, "_note", lambda line: None)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(no_grad=contextlib.nullcontext))
    prompt = "güneş gözlüklü bir kedi"
    assert local_ai.english(prompt) == prompt
    assert local_ai.english(prompt) == "a cat with sunglasses" == local_ai.english(prompt)


def test_low_memory_is_cleaned_before_a_request_and_too_little_is_refused(monkeypatch):
    gone = []
    monkeypatch.setattr(local_ai, "unload", lambda: gone.append("models"))
    monkeypatch.setattr(local_ai, "_unload_helpers", lambda: gone.append("helpers"))
    monkeypatch.setattr(local_ai, "_note", lambda line: None)
    monkeypatch.setattr(local_ai, "free_ram_gb", iter((2.0, 1.0)).__next__)
    with pytest.raises(RuntimeError, match="RAM"):
        local_ai.before_request()
    assert gone == ["models", "helpers"]


def test_the_face_is_drawn_again_at_every_speed(card, monkeypatch):
    # The redraw makes the face the person's; the training's tries run at the fast speed.
    card("NVIDIA GeForce GTX 1650", 4.0)
    monkeypatch.delenv("LOCAL_REDRAW", raising=False)
    for name in ("fast", "balanced"):
        local_ai.set_speed(name)
        assert local_ai.redraw_on(), name
    monkeypatch.setenv("LOCAL_REDRAW", "0")
    assert not local_ai.redraw_on()


def test_hardware_lock_is_reentrant():
    with local_ai._lock, local_ai._lock:
        assert local_ai._lock._depth == 2
    assert local_ai._lock._depth == 0


def test_the_picture_decoder_runs_in_full_precision_inside_a_half_precision_model():
    # Black pictures on GTX 16 cards: the fp16 decoder overflows. The decoder alone goes to
    # fp32; the latents it hands back stay in the model's precision.
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    diffusers = pytest.importorskip("diffusers")
    vae = diffusers.AutoencoderKL(block_out_channels=(8,), norm_num_groups=8, latent_channels=4,
                                  down_block_types=("DownEncoderBlock2D",), up_block_types=("UpDecoderBlock2D",))
    vae.to(torch.bfloat16)  # a half precision that also runs on the processor
    pipe = SimpleNamespace(vae=vae)
    assert local_ai.vae_in_full_precision(pipe)
    assert next(vae.parameters()).dtype == torch.float32
    picture = torch.rand(1, 3, 16, 16, dtype=torch.bfloat16)
    cudnn = torch.backends.cudnn
    before, seen = cudnn.enabled, []
    for part in (vae.encoder, vae.decoder):
        part.register_forward_pre_hook(lambda *_: seen.append(cudnn.enabled))
    try:
        # cuDNN off for the fp16 model (cudnn_off_for_fp16); the fp32 decoder still has it:
        # without, its convolutions took ~1.8 GB more at 640 px and a 4 GB card was reset.
        cudnn.enabled = False
        latents = vae.encode(picture).latent_dist.sample()
        assert latents.dtype == torch.bfloat16
        assert vae.decode(latents).sample.dtype == torch.float32
        assert seen == [True, True] and cudnn.enabled is False
    finally:
        cudnn.enabled = before
    assert not local_ai.vae_in_full_precision(pipe)  # once is enough


def test_attention_in_a_half_precision_model_is_worked_out_in_full_precision(monkeypatch):
    # GTX 16 cards: fp16 attention overflowed into NaN. Wrapped, it is computed in fp32 and
    # handed back in fp16, so the model around it is unchanged.
    torch = pytest.importorskip("torch")
    import torch.nn.functional as functional

    seen = []
    monkeypatch.setattr(functional, "scaled_dot_product_attention",
                        lambda q, k, v, *a, **kw: seen.append(q.dtype) or (q.float() @ k.float().transpose(-1, -2)).softmax(-1) @ v.float())
    matmul = torch.backends.cuda.matmul
    before = matmul.allow_fp16_reduced_precision_reduction  # a setting monkeypatch can't put back
    try:
        assert local_ai.attention_in_full_precision()
        q = torch.full((1, 1, 2, 4), 300.0, dtype=torch.float16)  # q·k = 360000: past fp16's 65504
        out = functional.scaled_dot_product_attention(q, q, q)
        assert seen == [torch.float32] and out.dtype == torch.float16 and torch.isfinite(out).all()
        assert not local_ai.attention_in_full_precision()  # once is enough
    finally:
        matmul.allow_fp16_reduced_precision_reduction = before


def test_a_black_picture_on_a_gtx_16_card_is_made_again_with_cudnn_off(card, monkeypatch):
    # No memory for fp32 on this computer: cuDNN's fp16 kernels go instead, and that is kept.
    import json
    import sys
    from types import SimpleNamespace

    cudnn = SimpleNamespace(enabled=True)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(backends=SimpleNamespace(cudnn=cudnn)))
    card("NVIDIA GeForce GTX 1650", 4.0)
    monkeypatch.setattr(local_ai, "total_ram_gb", lambda: 8.0)
    results = iter([picture(0), picture(120)])
    out = local_ai._checked(lambda: next(results))
    assert not local_ai.is_black(out) and cudnn.enabled is False
    assert json.load(open(local_ai.STATE))["cudnn_off"] is True
    assert not local_ai.full_precision()
    # Black again with cuDNN already off: the error says which guards were on.
    with pytest.raises(RuntimeError, match="cuDNN: off"):
        local_ai._checked(lambda: picture(0))


def test_swap_steps_are_saved_only_when_asked_and_a_failing_save_does_not_stop_the_swap(tmp_path, monkeypatch):
    from PIL import Image

    monkeypatch.setattr(local_ai, "DEBUG_DIR", str(tmp_path / "debug"))
    monkeypatch.setattr(local_ai, "_stage_dir", None)
    monkeypatch.delenv("LOCAL_DEBUG_STAGES", raising=False)
    local_ai._stage("1_rough_swap", Image.new("RGB", (8, 8)))
    assert not (tmp_path / "debug").exists()  # off by default: no photo on the disk
    monkeypatch.setenv("LOCAL_DEBUG_STAGES", "1")
    local_ai._stage("1_rough_swap", Image.new("RGB", (8, 8)))
    local_ai._stage("3_head_drawn", None)  # a step that did not happen
    saved = list((tmp_path / "debug").rglob("*.png"))
    assert [p.name for p in saved] == ["1_rough_swap.png"]
    monkeypatch.setattr(local_ai, "_stage_dir", str(tmp_path / "debug" / "missing" / "deeper"))
    local_ai._stage("2_x", Image.new("RGB", (8, 8)))  # cannot be written: noted, not raised


def test_a_mouth_closed_by_the_swap_is_told_under_the_result(monkeypatch):
    import numpy as np
    from PIL import Image
    import faceswap

    def face(gap):
        p = np.zeros((68, 2))
        p[48], p[54] = (110, 160), (150, 160)
        p[62], p[66] = (130, 158), (130, 158 + gap)
        return p

    head = types.SimpleNamespace(points=face(14), area=Image.new("L", (8, 8), 255))
    monkeypatch.setattr(faceswap, "_new_points", lambda out, h: face(2))
    local_ai.advice.clear()
    local_ai._mouth_check(Image.new("RGB", (8, 8)), [head])
    assert any("ağız" in a for a in local_ai.advice)
    local_ai.advice.clear()
    monkeypatch.setattr(faceswap, "_new_points", lambda out, h: face(13))
    local_ai._mouth_check(Image.new("RGB", (8, 8)), [head])
    assert local_ai.advice == []


def test_grain_and_jpeg_reach_what_the_edge_drawing_drew_past_the_face(monkeypatch):
    import faceswap

    photo = Image.new("RGB", (120, 120), (90, 90, 90))
    area = Image.new("L", photo.size, 0)
    area.paste(255, (40, 40, 80, 80))
    monkeypatch.setenv("LOCAL_REDRAW", "0")
    monkeypatch.setattr(faceswap, "available", lambda: True)
    monkeypatch.setattr(faceswap, "missing", lambda: [])
    monkeypatch.setattr(faceswap, "advise", lambda *a: [])
    monkeypatch.setattr(faceswap, "swap", lambda picture, *a, **k: (picture.copy(), area.copy()))
    monkeypatch.setattr(faceswap, "occluders", lambda rgb, a: None)
    monkeypatch.setattr(faceswap, "unload", lambda: None)

    def blend(picture, a, **k):  # the edge drawn a little past the face's area, below it
        out = picture.copy()
        out.paste((200, 180, 160), (40, 80, 80, 90))
        return out

    monkeypatch.setattr(local_ai, "_blend_face", blend)
    seen = {}
    monkeypatch.setattr(local_ai, "match_grain", lambda out, rgb, where: seen.setdefault("grain", where) and out)
    monkeypatch.setattr(local_ai, "match_jpeg", lambda out, rgb, where: seen.setdefault("jpeg", where) and out)
    local_ai.swap(photo, Image.new("RGB", (50, 50)))
    for step in ("grain", "jpeg"):
        assert seen[step].getpixel((60, 85)) == 255  # drawn past the face: matched too
        assert seen[step].getpixel((60, 60)) == 255 and seen[step].getpixel((5, 5)) == 0


def test_a_swap_is_timed_step_by_step_in_the_log_with_numbers_only_and_unchanged(monkeypatch):
    notes = []
    monkeypatch.setattr(local_ai, "_note", notes.append)
    monkeypatch.setattr(local_ai, "_timed_requests", 0)
    secret = "C:/Users/someone/selfie.jpg soft light prompt"

    def fake(image, face, edit_prompt="", **k):
        local_ai._lap("advise")
        local_ai._stage("1_rough_swap", None)
        if edit_prompt == "fail":
            raise local_ai.Blocked("no face")
        return b"png"

    monkeypatch.setattr(local_ai, "_swap", fake)
    assert local_ai.swap(Image.new("RGB", (8, 8)), Image.new("RGB", (8, 8)), edit_prompt=secret) == b"png"
    with pytest.raises(local_ai.Blocked):  # failing is not changed by the timing either
        local_ai.swap(Image.new("RGB", (8, 8)), Image.new("RGB", (8, 8)), edit_prompt="fail")
    lines = [json.loads(n.removeprefix("timing ")) for n in notes if n.startswith("timing ")]
    assert [(t["n"], t["cold"], t["ok"]) for t in lines] == [(1, True, True), (2, False, False)]
    assert [s["stage"] for s in lines[0]["stages"]] == ["advise", "1_rough_swap"]
    assert all(set(t) <= set(local_ai.TIMING_KEYS) for t in lines)
    assert not any(word in n for n in notes for word in ("selfie", "soft light", "Users"))  # no path, no prompt


def test_the_identity_adapter_loads_are_counted_only_while_a_request_is_timed(monkeypatch):
    monkeypatch.setattr(local_ai, "_face_id_missing", False)
    monkeypatch.setattr(local_ai, "_note", lambda *a: None)
    local_ai.timing.clear()
    assert local_ai._face_id_on(FaceIdPipe()) and not local_ai.timing  # not timed: nothing kept
    with local_ai._timed("swap"):
        local_ai._face_id_on(FaceIdPipe())
        local_ai._face_id_on(FaceIdPipe())
        monkeypatch.setattr(local_ai, "_face_id_missing", False)
        assert not local_ai._face_id_on(FaceIdPipe(missing=True))  # not had: not a load
    assert local_ai.timing["adapter_loads"] == 2


def test_full_precision_attention_is_worked_out_in_pieces_with_the_same_answer(monkeypatch):
    # The fp32 scores of a whole picture were larger than a 4 GB card and spilled into the
    # computer's memory (half an hour for one swap). In pieces of query rows: same answer.
    torch = pytest.importorskip("torch")
    import torch.nn.functional as functional

    real = functional.scaled_dot_product_attention
    calls = []

    def recorder(q, k, v, *a, **kw):
        calls.append(q.shape[-2])
        return real(q, k, v, *a, **kw)

    monkeypatch.setattr(functional, "scaled_dot_product_attention", recorder)
    matmul = torch.backends.cuda.matmul
    before = matmul.allow_fp16_reduced_precision_reduction
    try:
        assert local_ai.attention_in_full_precision()
        torch.manual_seed(0)
        q = torch.randn(1, 2, 64, 8).half()
        k = torch.randn(1, 2, 48, 8).half()
        v = torch.randn(1, 2, 48, 8).half()
        mask = torch.randn(1, 1, 64, 48).half()
        whole = real(q.float(), k.float(), v.float(), attn_mask=mask.float()).half()
        monkeypatch.setattr(local_ai, "ATTENTION_CHUNK_MB", 1 / 64)  # a few rows per piece
        out = functional.scaled_dot_product_attention(q, k, v, mask)
        assert len(calls) > 1 and max(calls) < 64 and sum(calls) == 64
        assert out.dtype == torch.float16 and torch.allclose(out.float(), whole.float(), atol=1e-3)
    finally:
        matmul.allow_fp16_reduced_precision_reduction = before


def test_the_graphics_card_is_capped_once_and_not_when_turned_off(monkeypatch):
    import sys
    from types import SimpleNamespace

    shares = []
    fake = SimpleNamespace(cuda=SimpleNamespace(set_per_process_memory_fraction=shares.append))
    monkeypatch.setitem(sys.modules, "torch", fake)
    monkeypatch.setattr(local_ai, "_card_capped", False)
    monkeypatch.setenv("LOCAL_CARD_CAP", "0")
    assert not local_ai.cap_card_memory() and shares == []
    monkeypatch.delenv("LOCAL_CARD_CAP")
    assert local_ai.cap_card_memory() and not local_ai.cap_card_memory()
    assert len(shares) == 1 and 0 < shares[0] < 1


def test_a_model_streamed_with_a_controlnet_is_not_loaded_again_for_the_next_try(card, monkeypatch):
    # A user's log, 4 GB card: after each try the inpainting model and the ControlNet were
    # loaded again from the disk (about a minute and a half per try).
    import sys
    from types import SimpleNamespace

    card("NVIDIA GeForce GTX 1650", 4.0)
    monkeypatch.setattr(local_ai, "_pipes", {})
    monkeypatch.setattr(local_ai, "_carried", {})
    monkeypatch.setattr(local_ai, "_controls_missing", set())
    monkeypatch.setattr(local_ai, "_note", lambda *a: None)
    monkeypatch.setattr(local_ai, "_place", lambda *a: None)
    monkeypatch.setattr(local_ai, "_from_pretrained", lambda *a, **k: object())
    loads = []
    monkeypatch.setattr(local_ai, "_load", lambda kind, model, *a, **k: loads.append(model) or base)

    class Pipe:
        unet = SimpleNamespace(device=SimpleNamespace(type="cpu"))

        def remove_all_hooks(self):
            pass

        def set_progress_bar_config(self, **k):
            pass

        def to(self, *a):
            return self

    made = SimpleNamespace(from_pipe=lambda pipe, controlnet: Pipe())
    monkeypatch.setitem(sys.modules, "diffusers", SimpleNamespace(
        ControlNetModel=object, StableDiffusionControlNetInpaintPipeline=made, AutoPipelineForInpainting=object))
    base = Pipe()
    model = local_ai.inpaint_models()[0]
    local_ai._pipes[f"inpaint:{model}"] = base

    pose = local_ai._with_pose(base)
    assert pose is not None and f"inpaint:{model}" not in local_ai._pipes  # streamed together
    assert local_ai._inpaint() == (base, True) and loads == []  # the next try: no loading
    assert local_ai._with_pose(local_ai._inpaint()[0]) is pose
    edge = local_ai._with_lines(local_ai._inpaint()[0])  # another ControlNet on the same model
    assert edge is not None and edge is not pose and local_ai._inpaint() == (base, True) and loads == []
    local_ai._pipes.clear()  # the ControlNet pipeline let go: the model goes with it
    assert local_ai._inpaint() == (base, True) and loads == [model]


def test_the_identity_adapter_stays_in_for_all_tries_of_a_head(monkeypatch):
    np = pytest.importorskip("numpy")
    import faceswap

    pipe = object()
    monkeypatch.setattr(local_ai, "_pipes", {"inpaint:m": pipe})
    monkeypatch.setattr(local_ai, "_inpaint", lambda: (local_ai._pipes["inpaint:m"], True))
    state = {"in": 0, "loads": 0}

    def on(p):
        state["in"] += 1
        state["loads"] += 1
        return True

    monkeypatch.setattr(local_ai, "_face_id_on", on)
    monkeypatch.setattr(local_ai, "_face_id_off", lambda p: state.update({"in": state["in"] - 1}))
    monkeypatch.setattr(local_ai, "_checked", lambda make, drawn=None: make())
    drawn_with = []
    monkeypatch.setattr(local_ai, "_fill", lambda prompt, rgb, *a, **k: drawn_with.append(state["in"]) or (rgb, rgb))
    monkeypatch.setattr(faceswap, "likeness", lambda *a: 0.5)
    monkeypatch.setattr(local_ai, "speed_override", "quality")
    assert local_ai.SPEEDS["quality"]["tries"] > 1
    photo = Image.new("RGB", (64, 64))
    area = Image.new("L", photo.size, 0)
    area.paste(255, (16, 16, 48, 48))
    head = faceswap.Head(np.ones(512, np.float32), area, Image.new("L", photo.size, 0), None)
    assert local_ai._redraw_heads(photo, [head, head]) is not None
    assert len(drawn_with) == 2 * local_ai.SPEEDS["quality"]["tries"] and set(drawn_with) == {1}
    assert state["loads"] == 1 and state["in"] == 0  # loaded once, and out again at the end


def test_a_request_s_loading_is_timed_apart_from_its_drawing_and_out_of_memory_retries_counted(card, monkeypatch):
    # "3_head_drawn: 25 min" alone did not say whether loads or drawing took it.
    card("NVIDIA GeForce GTX 1650", 4.0)
    notes = []
    monkeypatch.setattr(local_ai, "_note", notes.append)
    monkeypatch.setattr(local_ai, "_tight", 0)
    local_ai.timing.clear()
    with local_ai._spent("diffusion"):  # no request timed: nothing kept
        pass
    assert not local_ai.timing
    tries = iter([RuntimeError("CUDA out of memory"), "picture"])

    def make():
        got = next(tries)
        if isinstance(got, Exception):
            raise got
        return got

    with local_ai._timed("swap"):
        with local_ai._spent("model_load"):
            pass
        for _ in range(2):
            with local_ai._spent("diffusion"):
                pass
        assert local_ai._make(make) == "picture"
    line = json.loads([n for n in notes if n.startswith("timing ")][-1].removeprefix("timing "))
    assert line["model_load_calls"] == 1 and line["diffusion_calls"] == 2 and line["oom_retries"] == 1
    assert line["diffusion_ms"] >= 0 and "controlnet_load_ms" not in line  # only what happened


def test_the_hair_is_measured_at_each_step_in_numbers_only_and_a_failed_measure_never_stops_a_swap(monkeypatch):
    np = pytest.importorskip("numpy")
    import faceswap

    photo = Image.new("RGB", (200, 200), (30, 20, 10))
    kps = np.array([[80.0, 90], [120, 90], [100, 110], [85, 130], [115, 130]])
    old = np.zeros((200, 200), bool)
    old[40:80, 60:140] = True
    lines = []
    monkeypatch.setattr(local_ai, "_note", lines.append)
    monkeypatch.setattr(faceswap, "old_face_kps", lambda pic, head: kps)
    monkeypatch.setattr(faceswap, "placed_hair", lambda hair, k, size, photo=None: old)
    monkeypatch.setattr(faceswap, "hair_mask", lambda pic, k: old)
    head = faceswap.Head(None, Image.new("L", photo.size, 255), photo, None)
    watch = local_ai._hair_watch(photo, (None, old, kps), [head])
    for step in ("2_hair_on", "3_head_drawn", "5_settled"):
        local_ai._hair_note(watch, step, photo, photo)
    said = [line for line in lines if line.startswith("hair")]
    assert {s for s in ("source", "pose", "0_old", "1_placed", "2_hair_on", "3_head_drawn", "5_settled")
            if any(s in line for line in said)} == {"source", "pose", "0_old", "1_placed", "2_hair_on", "3_head_drawn", "5_settled"}
    for line in said:  # numbers and names only: no place on disk, no picture
        assert "/" not in line and "\\" not in line and "base64" not in line and len(line) < 300

    lines.clear()
    monkeypatch.setattr(faceswap, "hair_mask", lambda pic, k: 1 / 0)
    local_ai._hair_note(watch, "4_second_swap", photo, photo)  # does not raise
    assert lines == ["hair not measured: ZeroDivisionError"]
    monkeypatch.setenv("LOCAL_HAIR_METRICS", "0")
    assert local_ai._hair_watch(photo, (None, old, kps), [head]) == []


def test_hair_from_a_photo_turned_the_other_way_is_not_put_on_and_the_user_is_told(card, monkeypatch):
    np = pytest.importorskip("numpy")
    import faceswap

    card("NVIDIA GeForce GTX 1650", 4.0)
    photo = Image.new("RGB", (300, 300), (10, 120, 40))
    area = Image.new("L", photo.size, 0)
    area.paste(255, (100, 50, 200, 250))
    head = faceswap.Head(np.ones(512, np.float32), area, Image.new("L", photo.size, 0), None)
    front = np.array([[130.0, 120], [170, 120], [150, 140], [135, 160], [165, 160]])
    right, left = front.copy(), front.copy()
    right[2, 0] += 15  # the nose to one side: turned
    left[2, 0] -= 10  # and to the other
    monkeypatch.setattr(faceswap, "available", lambda: True)
    monkeypatch.setattr(faceswap, "missing", lambda: [])
    monkeypatch.setattr(faceswap, "swap", lambda picture, *a, **k: (picture.copy(), area.copy()))
    monkeypatch.setattr(faceswap, "advise", lambda *a: [])
    monkeypatch.setattr(faceswap, "glasses", lambda *a: None)
    monkeypatch.setattr(faceswap, "heads", lambda *a: [head])
    monkeypatch.setenv("LOCAL_HAIR_METRICS", "0")
    monkeypatch.setattr(local_ai, "_inpaint", lambda: (object(), True))  # no model is loaded in a test
    monkeypatch.setattr(local_ai, "_face_id_on", lambda pipe: True)
    monkeypatch.setattr(local_ai, "_face_id_off", lambda pipe: None)
    monkeypatch.setattr(local_ai, "_checked", lambda make, drawn=None: make())
    monkeypatch.setattr(local_ai, "_fill", lambda prompt, rgb, mask, *a, **k: (rgb, rgb))
    given, put = [], []
    monkeypatch.setattr(local_ai, "_redraw_heads", lambda pic, heads, words, glasses, kept=None, **k: given.append(kept))
    monkeypatch.setattr(faceswap, "put_hair", lambda pic, ph, got, h: put.append(1) or (pic, h, area))
    with_hair = Image.new("RGB", (60, 60))
    target = {"at": left}
    monkeypatch.setattr(faceswap, "old_face_kps", lambda pic, h: target["at"])
    monkeypatch.setattr(faceswap, "hair_in", lambda img, long=False: (None, None, right) if img is with_hair else None)

    local_ai.swap(photo, with_hair)
    assert not put and given[-1] == [None]  # not put on: the model draws the hair
    assert local_ai.checks.get("hair_turned") is True
    assert any("farklı yöne dönük" in a for a in local_ai.advice)
    target["at"] = right  # the same way: put on, nothing said
    local_ai.swap(photo, with_hair)
    assert put and given[-1] == [area] and "hair_turned" not in local_ai.checks
    assert not any("farklı yöne dönük" in a for a in local_ai.advice)


def test_an_old_head_whose_clearing_the_safety_checker_hid_stops_the_head_swap_and_points_to_the_face_swap(monkeypatch):
    np = pytest.importorskip("numpy")

    filled = np.full((40, 40, 3), 90, np.uint8)  # the old head already filled from round it
    mask = np.zeros((40, 40), np.uint8)
    mask[10:30, 10:30] = 255

    def hidden(*a, **k):
        raise local_ai.Blocked("modelin güvenlik filtresi sonucu birkaç denemede de gizledi; ... \"tişörtlü\" ...")

    monkeypatch.setattr(local_ai, "_blend_face", hidden)
    with pytest.raises(local_ai.Blocked) as told:
        local_ai._clear_head(filled, mask)
    # Not the advice for a costume ("tişörtlü"): nothing was asked to be worn; the face swap is.
    assert "yüzümü koy" in str(told.value) and "tişörtlü" not in str(told.value)

    drawn = np.full((40, 40, 3), 200, np.uint8)
    monkeypatch.setattr(local_ai, "_blend_face", lambda *a, **k: Image.fromarray(drawn))
    assert (local_ai._clear_head(filled, mask) == drawn).all()


def test_an_old_head_whose_clearing_was_hidden_is_cleared_again_lighter_and_says_so(monkeypatch):
    np = pytest.importorskip("numpy")

    filled = np.full((40, 40, 3), 90, np.uint8)
    mask = np.zeros((40, 40), np.uint8)
    mask[10:30, 10:30] = 255
    drawn = np.full((40, 40, 3), 200, np.uint8)
    tries = []

    def first_hidden(picture, area, prompt, strength, lines):
        tries.append(strength)
        if len(tries) == 1:
            raise local_ai.Blocked("hidden")
        return Image.fromarray(drawn)

    monkeypatch.setattr(local_ai, "_blend_face", first_hidden)
    monkeypatch.setattr(local_ai, "advice", [])
    assert (local_ai._clear_head(filled, mask) == drawn).all()
    # The second try asks the model for less, and the user hears that some old head may show.
    assert len(tries) == 2 and tries[1] < tries[0]
    assert any("eski kafadan" in a for a in local_ai.advice)


def test_a_face_swap_at_the_balanced_speed_is_drawn_fast_and_the_chosen_speed_is_kept(monkeypatch):
    seen = []
    monkeypatch.setattr(local_ai, "_swap", lambda *a, **k: seen.append(local_ai.speed()) or b"png")
    for chosen, drawn in (("balanced", "fast"), ("quality", "quality"), ("superfast", "superfast")):
        monkeypatch.setattr(local_ai, "_state", lambda chosen=chosen: {"speed": chosen})
        assert local_ai.swap(None, None) == b"png"
        assert seen[-1] == drawn, chosen
        assert local_ai.speed() == chosen and local_ai.speed_override is None  # the choice itself unchanged
    monkeypatch.setattr(local_ai, "_state", lambda: {"speed": "balanced"})
    monkeypatch.setattr(local_ai, "speed_override", "balanced")  # training sets its own: kept
    local_ai.swap(None, None)
    assert seen[-1] == "balanced"
