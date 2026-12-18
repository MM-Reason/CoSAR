"""Materials of the held object for EPIC-KITCHENS-100 noun classes, used to check that an action can produce a
collision sound of a given EPIC-Sounds class ("metal / ceramic collision": the held object is metal or ceramic).
Soft objects and food have no entry and are never sources of collision sounds. Beeps need an appliance noun."""
MAT = {
    "pan": "metal", "pot": "metal", "knife": "metal", "fork": "metal", "spoon": "metal wood plastic",
    "lid": "metal glass plastic", "tap": "metal", "hob": "metal glass", "kettle": "metal plastic", "can": "metal",
    "tray": "metal plastic", "colander": "metal plastic", "cutlery": "metal", "ladle": "metal plastic",
    "grater": "metal", "scissors": "metal", "tongs": "metal", "peeler:potato": "metal", "whisk": "metal",
    "spatula": "metal plastic wood", "sink": "metal", "rack:drying": "metal plastic", "maker:coffee": "metal plastic glass",
    "oven": "metal glass", "dishwasher": "metal plastic", "chopstick": "wood plastic metal", "clip": "plastic metal",
    "cap": "plastic metal", "top": "plastic metal", "scale": "plastic glass metal", "lighter": "plastic metal",
    "plate": "ceramic plastic", "bowl": "ceramic glass plastic metal", "cup": "ceramic plastic glass", "mug": "ceramic",
    "jug": "glass plastic ceramic metal", "glass": "glass", "jar": "glass plastic", "bottle": "glass plastic",
    "container": "plastic glass", "box": "paper plastic", "package": "paper plastic", "wrap:plastic": "plastic",
    "bin": "plastic metal", "blender": "plastic glass", "juicer": "plastic glass", "processor:food": "plastic",
    "microwave": "plastic glass", "fridge": "plastic", "freezer": "plastic", "button": "plastic",
    "board:chopping": "wood plastic", "cupboard": "wood", "drawer": "wood plastic", "pin:rolling": "wood",
    "brush": "plastic wood", "paper": "paper", "towel:kitchen": "paper", "napkin": "paper cloth", "cereal": "paper",
    "bag": "paper plastic", "cloth": "cloth", "towel": "cloth", "clothes": "cloth", "mat": "cloth plastic",
    "filter": "paper metal plastic",
}


def materials(noun_key):
    return set(MAT.get(noun_key, "").split())


def collision_materials(sound_class):
    if "collision" not in sound_class:
        return None
    head = sound_class.replace(" collision", "").replace("-only", "")
    return {m.strip() for m in head.split("/")}


APPLIANCE = {"hob", "oven", "microwave", "kettle", "maker:coffee", "dishwasher", "machine:washing", "scale", "blender",
             "processor:food", "juicer", "alarm", "button", "timer", "fridge", "freezer", "heat", "cooker", "toaster"}


def compatible(sound_class, noun_key):
    if sound_class == "beep":
        return noun_key in APPLIANCE
    need = collision_materials(sound_class)
    return True if need is None else bool(materials(noun_key) & need)
