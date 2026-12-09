"""Fixed evaluation seeds for the ten selected inputs, not used by repair."""
CASE_SEEDS = {
    "01_whale": (450, 400), "02_wavy_hair": (430, 550),
    "03_curly_hair": (560, 450), "04_ponytail": (550, 500),
    "05_long_wavy_hair": (420, 550),
}
CUSTOM_SEEDS = {
    "01_front_face": (0.44, 0.36), "02_side_flower": (0.67, 0.46),
    "03_seal": (0.66, 0.37), "04_bun_face": (0.40, 0.50),
    "05_jellyfish": (0.58, 0.13),
}

def evaluation_seed(name, shape):
    if name in CASE_SEEDS:
        if shape != (900, 900):
            raise ValueError(f"Unexpected case image shape: {name}: {shape}")
        return CASE_SEEDS[name]
    if name in CUSTOM_SEEDS:
        h, w = shape
        x, y = CUSTOM_SEEDS[name]
        return round(x*(w-1)), round(y*(h-1))
    raise ValueError(f"No evaluation seed for {name}")
