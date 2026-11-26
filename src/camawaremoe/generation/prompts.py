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
