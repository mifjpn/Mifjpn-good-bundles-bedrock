from pathlib import Path
import numpy as np
from PIL import Image

from bundle_solver import fbm_2d, height_to_normal_dx, save_pbr_triplet, write_json_nobom

Resample = getattr(Image, "Resampling", Image)

BUNDLE_VARIANTS = [
    ("bundle",            (0.62, 0.36, 0.19), (0.84, 0.70, 0.44), (0.88, 0.70, 0.28), 101),
    ("white_bundle",      (0.89, 0.87, 0.82), (0.72, 0.62, 0.44), (0.86, 0.88, 0.90), 127),
    ("light_gray_bundle", (0.62, 0.61, 0.58), (0.42, 0.38, 0.34), (0.80, 0.82, 0.85), 151),
    ("gray_bundle",       (0.32, 0.34, 0.37), (0.70, 0.62, 0.46), (0.74, 0.77, 0.82), 179),
    ("black_bundle",      (0.14, 0.13, 0.16), (0.78, 0.62, 0.26), (0.94, 0.76, 0.24), 211),
    ("brown_bundle",      (0.38, 0.22, 0.13), (0.78, 0.65, 0.42), (0.84, 0.56, 0.26), 239),
    ("red_bundle",        (0.64, 0.15, 0.17), (0.90, 0.74, 0.36), (0.94, 0.76, 0.24), 269),
    ("orange_bundle",     (0.84, 0.42, 0.14), (0.46, 0.28, 0.16), (0.90, 0.68, 0.24), 293),
    ("yellow_bundle",     (0.88, 0.70, 0.18), (0.50, 0.32, 0.16), (0.86, 0.60, 0.22), 317),
    ("lime_bundle",       (0.46, 0.74, 0.20), (0.84, 0.76, 0.48), (0.90, 0.74, 0.26), 347),
    ("green_bundle",      (0.18, 0.42, 0.24), (0.80, 0.66, 0.40), (0.88, 0.68, 0.26), 379),
    ("cyan_bundle",       (0.14, 0.52, 0.56), (0.84, 0.74, 0.50), (0.86, 0.72, 0.30), 409),
    ("light_blue_bundle", (0.34, 0.66, 0.84), (0.88, 0.84, 0.74), (0.88, 0.90, 0.94), 439),
    ("blue_bundle",       (0.18, 0.28, 0.62), (0.90, 0.76, 0.36), (0.94, 0.78, 0.26), 467),
    ("purple_bundle",     (0.44, 0.20, 0.62), (0.92, 0.76, 0.34), (0.95, 0.78, 0.26), 499),
    ("magenta_bundle",    (0.68, 0.20, 0.54), (0.92, 0.80, 0.46), (0.94, 0.78, 0.32), 523),
    ("pink_bundle",       (0.86, 0.50, 0.60), (0.94, 0.88, 0.76), (0.94, 0.76, 0.48), 557),
]


def synthesize_bundle_2d_pbr(leather_c, cord_c, metal_c, seed: int, state: str = "closed", res: int = 128):
    ux = np.linspace(-1.0, 1.0, res, dtype=np.float32)
    vy = np.linspace(-1.0, 1.0, res, dtype=np.float32)
    yy, xx = np.meshgrid(vy, ux, indexing="ij")

    wob_x = (fbm_2d(xx * 8.0 + 1.4, yy * 8.0, octaves=4, seed=seed) - 0.5) * 0.042
    wob_y = (fbm_2d(xx * 8.0, yy * 8.0 + 3.1, octaves=4, seed=seed + 19) - 0.5) * 0.042
    px, py = xx + wob_x, yy + wob_y

    pebble = fbm_2d(px * 28.0 + 3.0, py * 28.0 + 3.0, octaves=4, seed=seed + 43)
    mottle = fbm_2d(px * 5.5 + 2.2, py * 5.5 + 0.8, octaves=4, seed=seed + 71)

    lc = np.array(leather_c, dtype=np.float32)
    cc = np.array(cord_c, dtype=np.float32)
    mc = np.array(metal_c, dtype=np.float32)

    by = py - 0.28
    pouch_w = 0.58 + 0.14 * np.clip(by + 0.35, -0.3, 0.55)
    d_pouch = (px / np.maximum(pouch_w, 0.25)) ** 2 + (by / 0.54) ** 2
    in_pouch = (d_pouch <= 1.0) & (py >= -0.22)
    pouch_dome = np.sqrt(np.clip(1.0 - np.minimum(d_pouch, 1.0), 0.0, 1.0))

    pleat_phase = px / np.maximum(0.32 + np.maximum(py + 0.22, 0.0) * 0.85, 0.22)
    pleats = np.cos(pleat_phase * np.pi * 4.5) * np.exp(-((py + 0.05) ** 2) / 0.14)

    if state == "closed":
        collar_w = 0.24 + 0.42 * np.power(np.clip((-0.20 - py) / 0.42, 0.0, 1.0), 0.85)
        ruffle = 0.045 * np.cos(px * 22.0)
        in_collar = (py >= -0.60 + ruffle) & (py <= -0.16) & (np.abs(px) <= collar_w)
        in_interior = np.zeros((res, res), dtype=bool)
    else:
        collar_w = 0.42 + 0.30 * np.clip((-0.14 - py) / 0.48, 0.0, 1.0)
        ruffle = 0.04 * np.cos(px * 18.0)
        in_collar = (py >= -0.64 + ruffle) & (py <= -0.10) & (np.abs(px) <= collar_w)
        d_mouth = (px / 0.44) ** 2 + ((py + 0.38) / 0.19) ** 2
        in_interior = d_mouth <= 1.0

    cord_y = -0.20 + 0.03 * (px ** 2)
    in_cord = (np.abs(py - cord_y) <= 0.058) & (np.abs(px) <= (0.36 if state == "closed" else 0.48))
    braid = 0.5 + 0.5 * np.sin(px * 95.0 + py * 45.0)

    t_off = 0.28 if state == "closed" else 0.40
    in_tassel_l = (np.abs(px + t_off + 0.06 * np.sin((py + 0.2) * 5.0)) <= 0.038) & (py >= -0.20) & (py <= 0.30)
    in_tassel_r = (np.abs(px - t_off - 0.06 * np.cos((py + 0.2) * 4.6)) <= 0.038) & (py >= -0.20) & (py <= 0.26)
    in_beads = (
        (((px + t_off - 0.03) / 0.062) ** 2 + ((py - 0.29) / 0.062) ** 2 <= 1.0)
        | (((px - t_off + 0.02) / 0.062) ** 2 + ((py - 0.25) / 0.062) ** 2 <= 1.0)
    )

    in_grommets = np.zeros((res, res), dtype=bool)
    for gx in (-0.18, 0.0, 0.18):
        gr = ((px - gx) / 0.045) ** 2 + ((py - (cord_y - 0.01)) / 0.045) ** 2
        in_grommets |= (gr <= 1.0) & (gr >= 0.22)

    seam_arc = np.abs(d_pouch - 0.76) <= 0.045
    stitches = seam_arc & (py > 0.05) & (np.sin(np.arctan2(by, px) * 34.0) > 0.35)

    if state == "open_front":
        in_collar = in_collar & (py >= -0.34)
        in_interior = np.zeros((res, res), dtype=bool)

    leather_mottled = lc * (0.76 + 0.36 * mottle[..., None]) * (0.86 + 0.26 * pebble[..., None])
    body_col = leather_mottled * (0.56 + 0.54 * pouch_dome[..., None] + 0.16 * pleats[..., None])
    body_col = np.where(stitches[..., None], cc * 1.08, body_col)

    collar_dome = np.clip(1.0 - np.abs(px) / np.maximum(collar_w, 0.2), 0.0, 1.0)
    collar_col = leather_mottled * (0.58 + 0.48 * collar_dome[..., None] + 0.20 * np.cos(px * 22.0)[..., None])

    mask = in_pouch | in_collar | in_interior | in_cord | in_tassel_l | in_tassel_r | in_beads | in_grommets
    rgb = np.zeros((res, res, 3), dtype=np.float32)
    height = np.zeros((res, res), dtype=np.float32)
    metal_f = np.zeros((res, res), dtype=np.float32)
    rough_f = np.full((res, res), 174.0, dtype=np.float32)

    rgb = np.where(in_collar[..., None], np.clip(collar_col, 0.0, 1.0), rgb)
    height = np.where(in_collar, 0.44 + collar_dome * 0.26 + pebble * 0.08, height)

    if state == "open_back":
        rgb = np.where(in_interior[..., None], np.clip(lc * 0.24, 0.0, 1.0), rgb)
        height = np.where(in_interior, 0.16, height)

    stitch_h = stitches.astype(np.float32) * 0.06
    rgb = np.where(in_pouch[..., None], np.clip(body_col, 0.0, 1.0), rgb)
    height = np.where(in_pouch, 0.36 + pouch_dome * 0.48 + pleats * 0.08 + pebble * 0.07 + stitch_h, height)
    rough_f = np.where(in_pouch | in_collar, np.clip(158.0 + (1.0 - mottle) * 44.0, 118.0, 218.0), rough_f)

    rgb = np.where(in_grommets[..., None], np.clip(mc * (0.78 + 0.32 * pebble[..., None]), 0.0, 1.0), rgb)
    height = np.where(in_grommets, 0.78, height)
    metal_f = np.where(in_grommets, 236.0, metal_f)
    rough_f = np.where(in_grommets, 44.0, rough_f)

    cord_sh = cc * (0.70 + 0.40 * braid[..., None])
    in_all_cord = in_cord | in_tassel_l | in_tassel_r
    rgb = np.where(in_all_cord[..., None], np.clip(cord_sh, 0.0, 1.0), rgb)
    height = np.where(in_all_cord, 0.76 + braid * 0.12, height)
    rough_f = np.where(in_all_cord, 188.0, rough_f)

    rgb = np.where(in_beads[..., None], np.clip(mc * 1.05, 0.0, 1.0), rgb)
    height = np.where(in_beads, 0.88, height)
    metal_f = np.where(in_beads, 240.0, metal_f)
    rough_f = np.where(in_beads, 36.0, rough_f)

    metal = np.clip(np.rint(metal_f), 0, 255).astype(np.uint8)
    rough = np.clip(np.rint(rough_f), 0, 255).astype(np.uint8)
    rgba = np.concatenate([np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8), np.where(mask, 255, 0).astype(np.uint8)[..., None]], axis=-1)
    norm = height_to_normal_dx(height, strength=4.1)
    mer = np.stack([metal, np.zeros((res, res), dtype=np.uint8), rough, np.full((res, res), 255, dtype=np.uint8)], axis=-1)
    return rgba, norm, mer


def build_3d_handheld_bundles(pack_root: Path):
    models_dir = pack_root / "models" / "entity"
    att_dir = pack_root / "attachables"
    ent_tex_dir = pack_root / "textures" / "entity" / "mifjpn_bundles"
    items_dir = pack_root / "textures" / "items"

    write_json_nobom(models_dir / "mifjpn_bundle_3d.geo.json", {
        "format_version": "1.12.0",
        "minecraft:geometry": [{
            "description": {
                "identifier": "geometry.mifjpn.bundle_3d",
                "texture_width": 64,
                "texture_height": 64,
                "visible_bounds_width": 2,
                "visible_bounds_height": 2,
                "visible_bounds_offset": [0, 0.35, 0]
            },
            "bones": [
                {"name": "root_item", "pivot": [0, 0, 0], "binding": "q.item_slot_to_bone_name(c.item_slot)"},
                {
                    "name": "pouch_sack",
                    "parent": "root_item",
                    "pivot": [0.0, 3.6, 0.0],
                    "rotation": [1.5, -2.5, 1.0],
                    "cubes": [
                        {"origin": [-3.4, 0.0, -3.1], "size": [6.8, 4.6, 6.2], "uv": [0, 0]},
                        {"origin": [-2.9, 4.3, -2.6], "size": [5.8, 2.1, 5.2], "uv": [0, 0]}
                    ]
                },
                {
                    "name": "cinch_collar",
                    "parent": "pouch_sack",
                    "pivot": [0.0, 6.4, 0.0],
                    "cubes": [
                        {"origin": [-2.3, 6.1, -2.1], "size": [4.6, 1.2, 4.2], "uv": [32, 0]},
                        {"origin": [-2.7, 7.1, -2.4], "size": [5.4, 1.5, 4.8], "uv": [0, 32]}
                    ]
                },
                {
                    "name": "tassel_left",
                    "parent": "cinch_collar",
                    "pivot": [-2.3, 6.6, 0.2],
                    "rotation": [4.0, 0.0, 14.0],
                    "cubes": [
                        {"origin": [-2.9, 3.2, -0.3], "size": [0.8, 3.5, 0.8], "uv": [32, 0]},
                        {"origin": [-3.1, 2.5, -0.5], "size": [1.2, 1.0, 1.2], "uv": [32, 32]}
                    ]
                },
                {
                    "name": "tassel_right",
                    "parent": "cinch_collar",
                    "pivot": [2.3, 6.6, -0.2],
                    "rotation": [-4.0, 0.0, -13.0],
                    "cubes": [
                        {"origin": [2.1, 3.4, -0.7],  "size": [0.8, 3.3, 0.8], "uv": [32, 0]},
                        {"origin": [1.9, 2.7, -0.9],  "size": [1.2, 1.0, 1.2], "uv": [32, 32]}
                    ]
                }
            ]
        }]
    })

    write_json_nobom(pack_root / "animations" / "mifjpn_bundles_3d.animation.json", {
        "format_version": "1.8.0",
        "animations": {
            "animation.mifjpn.bundle.first_person": {
                "loop": True,
                "bones": {
                    "root_item": {
                        "position": [1.8, -2.6, -1.5],
                        "rotation": [12.0, -24.0, -5.0],
                        "scale": 0.82
                    },
                    "tassel_left": {
                        "rotation": ["4.0 + math.sin(q.life_time * 180.0) * 6.0", "0.0", "14.0 + math.cos(q.life_time * 150.0) * 4.5"]
                    },
                    "tassel_right": {
                        "rotation": ["-4.0 + math.cos(q.life_time * 175.0) * 6.0", "0.0", "-13.0 - math.sin(q.life_time * 155.0) * 4.5"]
                    }
                }
            },
            "animation.mifjpn.bundle.third_person": {
                "loop": True,
                "bones": {
                    "root_item": {
                        "position": [0.0, 1.2, -1.6],
                        "rotation": [70.0, 4.0, 0.0],
                        "scale": 0.74
                    }
                }
            }
        }
    })

    s = 64
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, s, endpoint=False, dtype=np.float32), np.linspace(0.0, 1.0, s, endpoint=False, dtype=np.float32), indexing="ij")
    tl = (xx < 0.5) & (yy < 0.5)
    tr = (xx >= 0.5) & (yy < 0.5)
    bl = (xx < 0.5) & (yy >= 0.5)
    br = (xx >= 0.5) & (yy >= 0.5)

    for item_id, lc, cc, mc, seed in BUNDLE_VARIANTS:
        for st, suffix in [("closed", ""), ("open_back", "_open_back"), ("open_front", "_open_front")]:
            rgba, norm, mer = synthesize_bundle_2d_pbr(lc, cc, mc, seed, state=st, res=128)
            save_pbr_triplet(items_dir, f"{item_id}{suffix}", rgba, norm, mer)

        n_peb = fbm_2d(xx * 24.0, yy * 24.0, octaves=4, seed=seed + 300)
        n_mot = fbm_2d(xx * 6.0, yy * 6.0, octaves=4, seed=seed + 331)
        braid = 0.5 + 0.5 * np.sin((xx + yy) * 110.0)
        pleat = 0.5 + 0.5 * np.cos(xx * 80.0)

        l_arr = np.array(lc, dtype=np.float32) * (0.76 + 0.36 * n_mot[..., None]) * (0.86 + 0.26 * n_peb[..., None])
        c_arr = np.array(cc, dtype=np.float32) * (0.72 + 0.38 * braid[..., None])
        r_arr = l_arr * (0.82 + 0.26 * pleat[..., None])
        m_arr = np.array(mc, dtype=np.float32) * (0.78 + 0.32 * n_peb[..., None])

        a_rgb = np.zeros((s, s, 3), dtype=np.float32)
        a_rgb = np.where(tl[..., None], np.clip(l_arr, 0.0, 1.0), a_rgb)
        a_rgb = np.where(tr[..., None], np.clip(c_arr, 0.0, 1.0), a_rgb)
        a_rgb = np.where(bl[..., None], np.clip(r_arr, 0.0, 1.0), a_rgb)
        a_rgb = np.where(br[..., None], np.clip(m_arr, 0.0, 1.0), a_rgb)

        a_h = np.where(tl, 0.52 + n_peb * 0.14, np.where(tr, 0.68 + braid * 0.14, np.where(bl, 0.56 + pleat * 0.16, 0.82)))
        a_m = np.where(br, 238, 0).astype(np.uint8)
        a_r_f = np.where(br, 38.0, np.where(tr, 188.0, np.clip(160.0 + (1.0 - n_mot) * 42.0, 118.0, 215.0)))
        a_r = np.clip(np.rint(a_r_f), 0, 255).astype(np.uint8)

        atlas_stem = f"bundle3d_{item_id}"
        save_pbr_triplet(
            ent_tex_dir, atlas_stem,
            np.concatenate([np.clip(np.rint(a_rgb * 255.0), 0, 255).astype(np.uint8), np.full((s, s, 1), 255, dtype=np.uint8)], axis=-1),
            height_to_normal_dx(a_h, strength=3.9),
            np.stack([a_m, np.zeros((s, s), dtype=np.uint8), a_r, np.full((s, s), 255, dtype=np.uint8)], axis=-1)
        )

        write_json_nobom(att_dir / f"{item_id}.attachable.json", {
            "format_version": "1.10.0",
            "minecraft:attachable": {
                "description": {
                    "identifier": f"minecraft:{item_id}",
                    "materials": {
                        "default": "entity_alphatest",
                        "enchanted": "entity_alphatest_glint"
                    },
                    "textures": {
                        "default": f"textures/entity/mifjpn_bundles/{atlas_stem}",
                        "enchanted": "textures/misc/enchanted_item_glint"
                    },
                    "geometry": {
                        "default": "geometry.mifjpn.bundle_3d"
                    },
                    "animations": {
                        "fp_hold": "animation.mifjpn.bundle.first_person",
                        "tp_hold": "animation.mifjpn.bundle.third_person"
                    },
                    "scripts": {
                        "animate": [
                            {"fp_hold": "c.is_first_person"},
                            {"tp_hold": "!c.is_first_person"}
                        ]
                    },
                    "render_controllers": ["controller.render.default"]
                }
            }
        })


def build_pack_icon(pack_root: Path):
    items_dir = pack_root / "textures" / "items"
    res = 128
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, res, dtype=np.float32), np.linspace(-1.0, 1.0, res, dtype=np.float32), indexing="ij")
    r = np.sqrt(xx * xx + yy * yy)

    bg = (
        np.array([0.09, 0.07, 0.06], np.float32) * (1.0 - np.clip(r * 0.56, 0.0, 0.72))[..., None]
        + np.array([0.44, 0.26, 0.14], np.float32) * np.exp(-(r ** 2) * 2.2)[..., None] * 0.68
    )
    border = ((np.abs(xx) > 0.92) | (np.abs(yy) > 0.92)) & ((np.abs(xx) < 0.97) & (np.abs(yy) < 0.97))
    bg = np.where(border[..., None], np.array([0.90, 0.70, 0.28], np.float32), bg)
    canvas = bg.copy()

    for fname, ang, sz, ox, oy in [
        ("cyan_bundle.png",  12.0, 72,  4, 34),
        ("red_bundle.png",  -12.0, 72, 52, 34),
        ("bundle.png",        0.0, 86, 21, 18),
    ]:
        im = Image.open(items_dir / fname).convert("RGBA").resize((sz, sz), Resample.LANCZOS).rotate(ang, resample=Resample.BICUBIC)
        sp = np.array(im, dtype=np.float32) / 255.0
        fg_a = sp[..., 3:4]
        sub = canvas[oy:oy + sz, ox:ox + sz]
        canvas[oy:oy + sz, ox:ox + sz] = sub * (1.0 - fg_a) + sp[..., :3] * fg_a

    u8 = np.concatenate([np.clip(np.rint(np.clip(canvas, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8), np.full((res, res, 1), 255, dtype=np.uint8)], axis=-1)
    Image.fromarray(u8).save(pack_root / "pack_icon.png", format="PNG", compress_level=5)