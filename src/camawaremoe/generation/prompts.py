"""Compositional prompts for VizWiz-style photos.

VizWiz images are casual phone snapshots of everyday things at home. Each prompt combines
the class description with a camera style, a composition and setting suited to the class
category, and a lighting condition. Degradations (blur, darkness, rotation, heavy cropping,
occlusion) are deliberately NOT prompted for; they are applied later in code.
"""

CAMERA = [
    "casual smartphone photo of",
    "amateur snapshot of",
    "phone camera picture of",
    "quick unposed phone photo of",
    "everyday photo taken with a phone of",
]

INDOOR_LIGHT = [
    "overhead ceiling light",
    "soft window light",
    "warm lamp light",
    "cool fluorescent light",
    "mixed daylight and indoor light",
]

OUTDOOR_LIGHT = ["daylight", "overcast sky", "late afternoon sun", "bright midday sun"]

HOME_SURFACES = [
    "on a kitchen counter", "on a wooden table", "on a bedspread", "on a desk",
    "on a bathroom counter", "on a carpeted floor", "on a couch cushion", "on a car seat",
    "on a store shelf", "on a cluttered dining table",
]

# (composition, setting choices, lighting choices) per category.
COMPOSITIONS = {
    "handheld": [
        "held up in one hand close to the camera",
        "held in a hand, slightly off-center",
        "close-up filling most of the frame",
        "seen from above",
        "next to everyday household clutter",
        "at a slight angle",
    ],
    "household": [
        "photographed from a few feet away",
        "close-up of part of it",
        "seen from standing height",
        "at an angle, slightly off-center",
        "with ordinary household clutter around it",
    ],
    "clothing": [
        "folded on a bed",
        "lying on the floor",
        "hanging on a hanger",
        "held up in front of the camera",
        "on a chair",
        "in an open drawer",
    ],
    "food": [
        "on a plate on a kitchen table",
        "held in a hand",
        "on a cutting board",
        "in a takeout container",
        "on a counter next to groceries",
        "close-up filling most of the frame",
    ],
}

FOOTWEAR = {630, 770, 774}  # slip-on shoe, running shoe, sandal
FOOTWEAR_COMPOSITIONS = [
    "on the floor by the front door",
    "on a shoe rack",
    "held up in a hand",
    "worn on a foot, seen from above",
    "in an open shoe box",
    "next to other shoes on a closet floor",
]

HOUSEHOLD_SETTINGS = [
    "in an ordinary lived-in home", "in a small apartment", "in a cluttered room",
    "in a modest house",
]

# Real-animal settings; animals also appear as toys, figurines and pictures (VizWiz has all).
ANIMAL_REAL = {
    291: "at a zoo", 292: "at a zoo", 296: "at a zoo",
    341: "on a farm",
    308: "sitting on a windowsill",
    309: "on a flower in a garden",
}
# (form, whether to place it on a household surface)
ANIMAL_FORMS = [
    ("real", False),
    ("a plush toy of {d}", True),
    ("a small figurine of {d}", True),
    ("a picture of {d} on a TV screen in a living room", False),
    ("an illustration of {d} on product packaging", True),
    ("a photo of {d} in an open book or magazine", False),
]

SCENE_VIEWS = [
    "seen from eye level",
    "wide view",
    "partial view",
    "taken while walking past",
]
SCENE_INDOOR = {582, 624, 762, 819, 886}  # grocery store, library, restaurant, stage, vending machine
SCENE_MEDIA = ["shown on a TV screen", "in a printed photo on a fridge door"]

VEHICLE_TOY_OK = {717, 751, 817, 867}  # whole vehicles; parts (mirror, wheel, seat belt) excluded
VEHICLE_REAL = [
    "parked on a residential street", "in a parking lot", "in a driveway",
    "driving past on a road",
]
VEHICLE_PART = [
    "seen from inside the car", "close-up", "seen from standing next to the car",
]

PERSON_FORMS = [
    "{d} on a baseball field during a game",
    "{d} shown on a TV screen in a living room",
    "{d} on a trading card held in a hand",
    "{d} on a poster on a bedroom wall",
]


def build_prompt(cls, rng):
    """Return (prompt, components) for one image of `cls`, using random.Random `rng`."""
    d = cls["description"]
    cat = cls["category"]
    camera = rng.choice(CAMERA)
    light = rng.choice(INDOOR_LIGHT)
    c = {"category": cat, "camera": camera}

    if cat == "handheld":
        comp = rng.choice(COMPOSITIONS["handheld"])
        setting = rng.choice(HOME_SURFACES)
        body = f"{d}, {comp}, {setting}"
    elif cat in ("household", "clothing", "food"):
        options = FOOTWEAR_COMPOSITIONS if cls["imagenet_idx"] in FOOTWEAR else COMPOSITIONS[cat]
        comp = rng.choice(options)
        setting = rng.choice(HOUSEHOLD_SETTINGS)
        body = f"{d}, {comp}, {setting}"
    elif cat == "animal":
        form, on_surface = rng.choice(ANIMAL_FORMS)
        comp, setting = form, None
        if form == "real":
            body = f"{d} {ANIMAL_REAL[cls['imagenet_idx']]}"
            light = rng.choice(OUTDOOR_LIGHT) if cls["imagenet_idx"] != 308 else light
        elif on_surface:
            setting = rng.choice(HOME_SURFACES)
            body = f"{form.format(d=d)}, {setting}"
        else:
            body = form.format(d=d)
    elif cat == "scene":
        comp = rng.choice(SCENE_VIEWS)
        setting = None
        indoor = cls["imagenet_idx"] in SCENE_INDOOR
        if rng.random() < 0.1:  # occasionally a picture of the scene, as in VizWiz
            media = rng.choice(SCENE_MEDIA)
            body = f"{d}, {media}"
            comp = media
        else:
            body = f"{d}, {comp}"
            light = light if indoor else rng.choice(OUTDOOR_LIGHT)
    elif cat == "vehicle":
        setting = None
        if cls["imagenet_idx"] in VEHICLE_TOY_OK:
            if rng.random() < 0.15:
                comp = "toy model"
                body = f"a toy model of {d}, {rng.choice(HOME_SURFACES)}"
            else:
                comp = rng.choice(VEHICLE_REAL)
                body = f"{d}, {comp}"
                light = rng.choice(OUTDOOR_LIGHT)
        else:
            comp = rng.choice(VEHICLE_PART)
            body = f"{d}, {comp}"
            light = rng.choice(OUTDOOR_LIGHT)
    elif cat == "person":
        comp = rng.choice(PERSON_FORMS)
        setting = None
        body = comp.format(d=d)
        if "field" in comp:
            light = rng.choice(OUTDOOR_LIGHT)
    else:
        raise ValueError(f"unknown category {cat!r} for {cls['name']}")

    c.update(composition=comp, setting=setting, lighting=light)
    return f"{camera} {body}, {light}.", c


# ---------------------------------------------------------------------------------------------
# Prompt version 2: subject first, per-class detail and plausible settings.
#
# v1 (above) leads with the camera style and stacks clutter/setting/lighting phrases, which can
# crowd out the object. v2 puts the class's detailed visual description first, adds a single
# setting chosen from the class's own plausible settings, and ends with the photo style. Animal,
# vehicle, person and scene forms are weighted toward the ones diffusion models render reliably.
# v1 is kept unchanged so manifests (and runs in progress) built with it stay reproducible.
# ---------------------------------------------------------------------------------------------

# Each setting key has "room" phrases (for large things: "in a kitchen") and "surface" phrases
# (for things that sit on something: "on a kitchen counter").
SETTINGS = {
    "kitchen": {"room": ["in a home kitchen", "in a small kitchen"],
                "surface": ["on a kitchen counter", "on a kitchen counter next to the sink"]},
    "dining": {"room": ["in a dining room"], "surface": ["on a dining table", "on a kitchen table at home"]},
    "living": {"room": ["in a living room"], "surface": ["on a coffee table in a living room", "on a couch"]},
    "bedroom": {"room": ["in a bedroom"], "surface": ["on a bed", "on a bedside table"]},
    "bathroom": {"room": ["in a bathroom"], "surface": ["on a bathroom counter", "on a shelf in a bathroom"]},
    "office": {"room": ["in a home office"], "surface": ["on a home office desk", "on a desk next to a computer"]},
    "laundry": {"room": ["in a laundry room"], "surface": ["on top of a washing machine"]},
    "garage": {"room": ["in a garage"], "surface": ["on a workbench in a garage"]},
    "hallway": {"room": ["in a hallway", "by the front door"],
                "surface": ["on a hallway table", "on the floor by the front door"]},
    "closet": {"room": ["in a closet"], "surface": ["on a closet shelf"]},
    "store": {"room": ["in a store aisle"], "surface": ["on a store shelf"]},
    "restaurant": {"room": ["in a restaurant"], "surface": ["on a restaurant table", "on a cafe table"]},
    "car": {"room": ["seen from inside a car"], "surface": ["on a car seat", "on a car dashboard"]},
    "window": {"room": ["on a window"], "surface": ["on a windowsill", "on a window pane"]},
    "street": {"room": ["on a residential street", "on a city sidewalk"]},
    "yard": {"room": ["in a backyard", "in front of a house"]},
    "parking": {"room": ["in a parking lot"]},
    "park": {"room": ["in a park", "at a playground"]},
    "garden": {"room": ["in a garden", "on a flower in a garden"]},
    "zoo": {"room": ["at a zoo", "in a zoo enclosure"]},
    "farm": {"room": ["on a farm", "in a farm pen"]},
}
OUTDOOR_SETTINGS = {"street", "yard", "parking", "park", "garden", "zoo", "farm"}

CAMERA_V2 = [
    "Casual smartphone photo",
    "Amateur phone snapshot",
    "Unposed phone camera picture",
    "Everyday photo taken with a phone",
]

COMPOSITIONS_V2 = {
    "handheld": ["held in one hand", "held up close to the camera", "close-up", "seen from above",
                 "at a slight angle", "on its own"],
    "household": ["seen from a few feet away", "seen from standing height", "close-up of the front",
                  "at a slight angle"],
    "clothing": ["folded", "laid flat", "hanging on a hanger", "held up in front of the camera"],
    "food": ["on a plate", "held in a hand", "on a cutting board", "close-up", "seen from above"],
}
FOOTWEAR_V2 = ["on the floor", "on a shoe rack", "held up in a hand", "worn on a foot, seen from above"]

# (form template, weight, whether to add a household setting). {label} = clip_label.
ANIMAL_FORMS_V2 = [
    ("real", 0.6, False),
    ("A plush toy {label}", 0.15, True),
    ("A small plastic {label} figurine", 0.1, True),
    ("A product box with a large printed picture of a {label}", 0.05, True),
    ("An open children's picture book showing a photo of a {label}", 0.05, False),
    ("A TV screen in a living room showing a {label}", 0.05, False),
]
TOY_SURFACES = ["kitchen", "living", "bedroom", "office"]

SCENE_VIEWS_V2 = ["seen from eye level", "wide view", "seen while walking past"]
PERSON_FORMS_V2 = [
    ("{d} on a baseball field during a game", 0.55),
    ("A TV screen in a living room showing {d_lower} during a game", 0.2),
    ("A baseball trading card showing {d_lower}, held in a hand", 0.15),
    ("A poster on a bedroom wall showing {d_lower}", 0.1),
]


def _weighted(rng, items, weight_index=1):
    total = sum(it[weight_index] for it in items)
    x = rng.random() * total
    for it in items:
        x -= it[weight_index]
        if x <= 0:
            return it
    return items[-1]


def _detail(cls, rng):
    """(text, setting keys) for one image. A class's `detail` is a string, or a list of variants;
    a variant can be {"text", "settings"} when it belongs in different places (kitchen vs wood stove)."""
    d = cls["detail"]
    if isinstance(d, list):
        d = rng.choice(d)
    if isinstance(d, dict):
        return d["text"], d["settings"]
    return d, cls["settings"]


def _setting(keys, rng, kind, settings=SETTINGS):
    """(phrase, outdoor?) for one of the given setting keys; kind is "room" or "surface"."""
    key = rng.choice(keys)
    options = settings[key]
    return rng.choice(options.get(kind) or options["room"]), key in OUTDOOR_SETTINGS


def _subject_v2(cls, rng, settings=SETTINGS):
    """(subject, components) for one image of `cls`: the v2 prompt without its photo-style ending.

    Camera and lighting are drawn here too, in v2's original order, so v2 prompts stay identical.
    """
    cat = cls["category"]
    idx = cls["imagenet_idx"]
    detail, keys = _detail(cls, rng)
    camera = rng.choice(CAMERA_V2)
    outdoor = False
    setting = None

    if cat in ("handheld", "household", "clothing", "food"):
        options = FOOTWEAR_V2 if idx in FOOTWEAR else COMPOSITIONS_V2[cat]
        comp = rng.choice(options)
        # Large household things and footwear "on the floor" need a room; the rest sit on surfaces.
        kind = "room" if cat == "household" or idx in FOOTWEAR else "surface"
        setting, outdoor = _setting(keys, rng, kind, settings)
        subject = f"{detail}, clearly visible, {comp}, {setting}"
    elif cat == "animal":
        form, _, on_surface = _weighted(rng, ANIMAL_FORMS_V2)
        comp = form
        if form == "real":
            setting, outdoor = _setting(keys, rng, "room" if idx != 308 else "surface", settings)
            outdoor = outdoor and idx != 308  # houseflies are indoors
            subject = f"{detail}, clearly visible, {setting}"
        else:
            subject = form.format(label=cls["clip_label"])
            if on_surface:
                setting, outdoor = _setting(TOY_SURFACES, rng, "surface", settings)
                subject += f", {setting}"
    elif cat == "scene":
        indoor = idx in SCENE_INDOOR
        if rng.random() < 0.05:
            comp = "shown on a TV screen"
            subject = f"A TV screen in a living room showing {detail[0].lower() + detail[1:]}"
        else:
            comp = rng.choice(SCENE_VIEWS_V2)
            subject = f"{detail}, {comp}"
            if keys:
                setting, outdoor = _setting(keys, rng, "room", settings)
                subject += f", {setting}"
            else:
                outdoor = not indoor
    elif cat == "vehicle":
        if idx in VEHICLE_TOY_OK and rng.random() < 0.1:
            comp = "toy model"
            setting, outdoor = _setting(TOY_SURFACES, rng, "surface", settings)
            subject = f"A toy model of {detail[0].lower() + detail[1:]}, {setting}"
        else:
            comp = rng.choice(["seen from the side", "seen from the front", "at an angle"]
                              if idx in VEHICLE_TOY_OK else ["close-up", "seen from standing next to the car"])
            setting, outdoor = _setting(keys, rng, "room", settings)
            subject = f"{detail}, clearly visible, {comp}, {setting}"
            outdoor = outdoor or idx in VEHICLE_TOY_OK
    elif cat == "person":
        form, _ = _weighted(rng, PERSON_FORMS_V2)
        comp = form
        subject = form.format(d=detail, d_lower=detail[0].lower() + detail[1:])
        outdoor = "field" in form
    else:
        raise ValueError(f"unknown category {cat!r} for {cls['name']}")

    light = rng.choice(OUTDOOR_LIGHT if outdoor else INDOOR_LIGHT)
    parts = {"version": 2, "category": cat, "detail": detail, "composition": comp,
             "setting": setting, "camera": camera, "lighting": light}
    return subject, parts


def build_prompt_v2(cls, rng):
    """Return (prompt, components) for one image of `cls` (prompt version 2)."""
    subject, parts = _subject_v2(cls, rng)
    return f"{subject}. {parts['camera']}, {parts['lighting']}.", parts


# ---------------------------------------------------------------------------------------------
# Prompt version 3: for image-to-image from real VizWiz photos.
#
# The source photo already brings the phone-camera look, lighting and quality issues, so the
# prompt only says what should be in the picture: v2's subject and setting, without the camera
# style and lighting phrases (which would compete with the source image).
# ---------------------------------------------------------------------------------------------


BEE = 309
GUITARS = {402, 546}  # acoustic, electric


def _settings_v3(cls):
    """v2's setting phrases, minus the ones that don't fit this class (v2 itself is frozen):
    only a bee sits "on a flower"; clothing and guitars go on the bed, not on a bedside table."""
    settings = {k: dict(v) for k, v in SETTINGS.items()}
    if cls["imagenet_idx"] != BEE:
        settings["garden"]["room"] = ["in a garden"]
    if cls["category"] == "clothing" or cls["imagenet_idx"] in GUITARS:
        settings["bedroom"]["surface"] = ["on a bed"]
    return settings


def build_prompt_v3(cls, rng):
    """Return (prompt, components) for one img2img image of `cls` (prompt version 3)."""
    subject, parts = _subject_v2(cls, rng, _settings_v3(cls))
    return f"{subject}.", {**parts, "version": 3, "camera": None, "lighting": None}


PROMPT_BUILDERS = {1: build_prompt, 2: build_prompt_v2, 3: build_prompt_v3}
