"""Prompts for img2img from real VizWiz photos.

The source photo already brings the phone-camera look, lighting and quality issues, so a prompt
only says what should be in the picture: the class's detailed visual description, a composition
suited to its category, and one setting chosen from the class's own plausible settings. Animal,
vehicle, person and scene forms are weighted toward the ones diffusion models render reliably.
Degradations (blur, darkness, rotation, heavy cropping, occlusion) are not prompted for.

Prompt versions are frozen: changing what a version draws from the rng, or in what order,
changes every manifest built with it, so a run in progress could no longer resume. A new prompt
style is a new version in PROMPT_BUILDERS, picked with `prompt_version` in the config. Versions
1 and 2 were text-to-image and are retired; 3 is the img2img prompt.
"""

FOOTWEAR = {630, 770, 774}  # slip-on shoe, running shoe, sandal
SCENE_INDOOR = {582, 624, 762, 819, 886}  # grocery store, library, restaurant, stage, vending machine
VEHICLE_TOY_OK = {717, 751, 817, 867}  # whole vehicles; parts (mirror, wheel, seat belt) excluded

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

COMPOSITIONS = {
    "handheld": ["held in one hand", "held up close to the camera", "close-up", "seen from above",
                 "at a slight angle", "on its own"],
    "household": ["seen from a few feet away", "seen from standing height", "close-up of the front",
                  "at a slight angle"],
    "clothing": ["folded", "laid flat", "hanging on a hanger", "held up in front of the camera"],
    "food": ["on a plate", "held in a hand", "on a cutting board", "close-up", "seen from above"],
}
FOOTWEAR_COMPOSITIONS = ["on the floor", "on a shoe rack", "held up in a hand", "worn on a foot, seen from above"]

# (form template, weight, whether to add a household setting). {label} = clip_label.
ANIMAL_FORMS = [
    ("real", 0.6, False),
    ("A plush toy {label}", 0.15, True),
    ("A small plastic {label} figurine", 0.1, True),
    ("A product box with a large printed picture of a {label}", 0.05, True),
    ("An open children's picture book showing a photo of a {label}", 0.05, False),
    ("A TV screen in a living room showing a {label}", 0.05, False),
]
TOY_SURFACES = ["kitchen", "living", "bedroom", "office"]

SCENE_VIEWS = ["seen from eye level", "wide view", "seen while walking past"]
PERSON_FORMS = [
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


def _setting(keys, rng, kind, settings):
    """(phrase, outdoor?) for one of the given setting keys; kind is "room" or "surface"."""
    key = rng.choice(keys)
    options = settings[key]
    return rng.choice(options.get(kind) or options["room"]), key in OUTDOOR_SETTINGS


BEE = 309
GUITARS = {402, 546}  # acoustic, electric


def _class_settings(cls):
    """SETTINGS minus the phrases that don't fit this class:
    only a bee sits "on a flower"; clothing and guitars go on the bed, not on a bedside table."""
    settings = {k: dict(v) for k, v in SETTINGS.items()}
    if cls["imagenet_idx"] != BEE:
        settings["garden"]["room"] = ["in a garden"]
    if cls["category"] == "clothing" or cls["imagenet_idx"] in GUITARS:
        settings["bedroom"]["surface"] = ["on a bed"]
    return settings


def build_prompt(cls, rng):
    """Return (prompt, components) for one image of `cls` (prompt version 3), using random.Random `rng`."""
    settings = _class_settings(cls)
    cat = cls["category"]
    idx = cls["imagenet_idx"]
    detail, keys = _detail(cls, rng)
    rng.randrange(4)  # retired camera-style draw: kept so the rng sequence (and every manifest) is unchanged
    outdoor = False
    setting = None

    if cat in ("handheld", "household", "clothing", "food"):
        options = FOOTWEAR_COMPOSITIONS if idx in FOOTWEAR else COMPOSITIONS[cat]
        comp = rng.choice(options)
        # Large household things and footwear "on the floor" need a room; the rest sit on surfaces.
        kind = "room" if cat == "household" or idx in FOOTWEAR else "surface"
        setting, outdoor = _setting(keys, rng, kind, settings)
        subject = f"{detail}, clearly visible, {comp}, {setting}"
    elif cat == "animal":
        form, _, on_surface = _weighted(rng, ANIMAL_FORMS)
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
            comp = rng.choice(SCENE_VIEWS)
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
        form, _ = _weighted(rng, PERSON_FORMS)
        comp = form
        subject = form.format(d=detail, d_lower=detail[0].lower() + detail[1:])
        outdoor = "field" in form
    else:
        raise ValueError(f"unknown category {cat!r} for {cls['name']}")

    rng.randrange(4 if outdoor else 5)  # retired lighting draw (4 outdoor / 5 indoor phrases), as above
    parts = {"version": 3, "category": cat, "detail": detail, "composition": comp,
             "setting": setting, "camera": None, "lighting": None}
    return f"{subject}.", parts


PROMPT_BUILDERS = {3: build_prompt}
