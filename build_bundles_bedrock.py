import uuid
import time
import shutil
import zipfile
from pathlib import Path

from bundle_solver import write_json_nobom
from bundle_assets import (
    build_3d_handheld_bundles,
    build_pack_icon,
)

BASE_DIR = Path.cwd()
PACK_DIR = BASE_DIR / "Mifjpn-Good-Bundles-Bedrock"
MCPACK_PATH = BASE_DIR / "Mifjpn-Good-Bundles-Bedrock.mcpack"


def package_mcpack(src_dir: Path, mcpack_path: Path):
    if mcpack_path.exists():
        mcpack_path.unlink()
    with zipfile.ZipFile(mcpack_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fp in sorted(src_dir.rglob("*")):
            if fp.is_file():
                zf.write(fp, fp.relative_to(src_dir).as_posix())


def main():
    t0 = time.perf_counter()
    if PACK_DIR.exists():
        shutil.rmtree(PACK_DIR)
    PACK_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/3] Synthesizing 17 Artisanal Oiled-Leather 3D Attachable Bundles & 51 128x PBR Item States (closed/open)...")
    build_3d_handheld_bundles(PACK_DIR)

    print("[2/3] Rendering 128x trio showcase pack_icon.png...")
    build_pack_icon(PACK_DIR)

    print("[3/3] Writing manifest.json (min_engine_version: [1, 26, 0]) & packaging Mifjpn-Good-Bundles-Bedrock.mcpack...")
    write_json_nobom(PACK_DIR / "manifest.json", {
        "format_version": 2,
        "header": {
            "name": "Mifjpn 3D Artisanal Bundles PBR (Bedrock)",
            "description": "17 Oiled-Leather & Suede 3D Attachable Bundles, Swinging Brass Tassels & 128x Open/Closed PBR for Bedrock 26.0+",
            "uuid": str(uuid.uuid5(uuid.NAMESPACE_DNS, "mifjpn.good.bundles.bedrock.pbr.header.v1")),
            "version": [1, 0, 0],
            "min_engine_version": [1, 26, 0]
        },
        "modules": [{
            "type": "resources",
            "uuid": str(uuid.uuid5(uuid.NAMESPACE_DNS, "mifjpn.good.bundles.bedrock.pbr.module.v1")),
            "version": [1, 0, 0]
        }],
        "capabilities": ["pbr"]
    })

    package_mcpack(PACK_DIR, MCPACK_PATH)
    elapsed = time.perf_counter() - t0
    print(f"[OK] Built {PACK_DIR.name} in {elapsed:.2f}s -> {MCPACK_PATH.name} ({MCPACK_PATH.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()