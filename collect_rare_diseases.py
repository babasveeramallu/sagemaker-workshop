"""
collect_rare_diseases.py

Downloads public X-ray images from NIH Open-i into class folders and augments
them up to a target count. Despite the filename, this script now supports both
the original rare-disease classes and additional trauma / baseline classes.

Usage:
    python collect_rare_diseases.py
    python collect_rare_diseases.py --classes bone_cancer normal sprain fracture
    python collect_rare_diseases.py --augment-only --classes bone_cancer

Note:
        When --classes is provided, the script automatically adds:
            - osteomyelitis
            - pagets_disease
        so rare-disease classes are not accidentally skipped.

Output structure:
    datasets/
        bone_cancer/
        osteomyelitis/
        pagets_disease/
        normal/
        sprain/
        fracture/
"""

import argparse
import os
import time
import requests
from pathlib import Path
from PIL import Image
from io import BytesIO
import torchvision.transforms as T
import torchvision.transforms.functional as TF
import random

# ── Config ────────────────────────────────────────────────────────────────────
OUTPUT_DIR     = Path("datasets")   # matches build_csv.py expectation
DEFAULT_TARGET_PER_CLASS = 120
DEFAULT_MAX_RAW_FETCH    = 60
SLEEP_BETWEEN  = 0.4     # seconds between API calls (be polite to NIH servers)
ALWAYS_INCLUDE_CLASSES = ["osteomyelitis", "pagets_disease"]

# Open-i API base  ←  NIH's public image search, no API key required
# Docs: https://openi.nlm.nih.gov/api/search
OPENI_BASE = "https://openi.nlm.nih.gov/api/search"
IMG_BASE   = "https://openi.nlm.nih.gov/"

# Search queries per class.
# 'm=xr' filters to X-ray images in Open-i.
# We try both MedPix-only and unrestricted Open-i searches because some topics
# are sparse in MedPix alone.
CLASS_SPECS = {
    "bone_cancer": {
        "queries": [
            "bone cancer xray",
            "osteosarcoma radiograph",
            "bone tumor xray",
            "osteogenic sarcoma xray",
        ],
        "modality": "xr",
    },
    "osteomyelitis": {
        "queries": ["osteomyelitis bone xray", "osteomyelitis radiograph"],
        "modality": "xr",
    },
    "pagets_disease": {
        "queries": ["paget disease bone xray", "osteitis deformans radiograph", "paget bone radiograph"],
        "modality": "xr",
    },
    "normal": {
        "queries": [
            "normal wrist xray",
            "normal knee xray",
            "normal ankle xray",
            "normal elbow xray",
            "normal hand radiograph",
        ],
        "modality": "xr",
    },
    "sprain": {
        "queries": [
            "ankle sprain xray",
            "wrist sprain radiograph",
            "sprain xray",
        ],
        "modality": "xr",
    },
    "fracture": {
        "queries": [
            "bone fracture xray",
            "fracture radiograph",
            "broken bone xray",
            "wrist fracture xray",
        ],
        "modality": "xr",
    },
}

# ── Augmentation pipeline (keeps medical appearance intact) ───────────────────
# Conservative augmentations — no colour jitter or aggressive crops that would
# distort clinically relevant bone density gradients
AUG_TRANSFORMS = T.Compose([
    T.RandomHorizontalFlip(p=0.5),
    T.RandomRotation(degrees=10),
    T.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
    T.RandomAutocontrast(p=0.3),
])


def fetch_image_urls(query: str, modality: str, max_results: int = 30, collection: str | None = "mpx") -> list[str]:
    """
    Pages through the Open-i search API and collects direct image URLs.
    Returns a list of absolute image URLs.
    """
    urls   = []
    page   = 1
    per_pg = 10  # Open-i default; increase for fewer requests

    while len(urls) < max_results:
        params = {
            "query": query,
            "m"    : modality,
            "it"   : "x",          # image type: x = include images
            "p"    : page,
            "n"    : per_pg,
        }
        if collection:
            params["coll"] = collection
        try:
            resp = requests.get(OPENI_BASE, params=params, timeout=15)
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            print(f"    API error on page {page}: {e}")
            break

        results = data.get("list", [])
        if not results:
            break  # no more pages

        for item in results:
            # 'imgLarge' is the full-res X-ray; fall back to 'imgThumb'
            img_path = item.get("imgLarge") or item.get("imgThumb")
            if img_path:
                full_url = IMG_BASE + img_path.lstrip("/")
                urls.append(full_url)
            if len(urls) >= max_results:
                break

        page += 1
        time.sleep(SLEEP_BETWEEN)

    return urls


def download_image(url: str, save_path: Path) -> bool:
    """Downloads a single image and saves it as JPEG. Returns True on success."""
    try:
        r = requests.get(url, timeout=20)
        r.raise_for_status()
        img = Image.open(BytesIO(r.content)).convert("RGB")
        img.save(save_path, "JPEG", quality=95)
        return True
    except Exception as e:
        print(f"    Failed {url}: {e}")
        return False


def augment_to_target(class_dir: Path, target: int):
    """
    Takes existing images in class_dir and applies augmentations until
    the folder contains at least `target` images.
    """
    existing = list(class_dir.glob("*.jpg"))
    if len(existing) == 0:
        print(f"  No images found in {class_dir} — skipping augmentation")
        return

    aug_count = 0
    idx       = 0
    while len(list(class_dir.glob("*.jpg"))) < target:
        src_path = existing[idx % len(existing)]
        img      = Image.open(src_path).convert("RGB")
        aug_img  = AUG_TRANSFORMS(img)

        save_name = class_dir / f"aug_{aug_count:04d}.jpg"
        aug_img.save(save_name, "JPEG", quality=95)

        aug_count += 1
        idx       += 1

    total = len(list(class_dir.glob("*.jpg")))
    print(f"  Augmentation done → {total} total images ({aug_count} generated)")


def resolve_requested_classes(names: list[str] | None) -> list[dict]:
    if not names:
        names = list(CLASS_SPECS.keys())
    else:
        # Keep core rare-disease classes included even with custom subsets.
        for cls_name in ALWAYS_INCLUDE_CLASSES:
            if cls_name not in names:
                names.append(cls_name)

    invalid = [name for name in names if name not in CLASS_SPECS]
    if invalid:
        valid = ", ".join(sorted(CLASS_SPECS))
        raise SystemExit(f"Unknown classes: {', '.join(invalid)}\nValid options: {valid}")

    return [{"name": name, **CLASS_SPECS[name]} for name in names]


# ── Main ──────────────────────────────────────────────────────────────────────
def main(selected_classes: list[str] | None = None, target_per_class: int = DEFAULT_TARGET_PER_CLASS, max_raw_fetch: int = DEFAULT_MAX_RAW_FETCH, augment_only: bool = False):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    classes = resolve_requested_classes(selected_classes)

    if augment_only:
        print("Augment-only mode — skipping downloads")
        for cls in classes:
            class_dir = OUTPUT_DIR / cls["name"]
            class_dir.mkdir(exist_ok=True)
            print(f"\nAugmenting {cls['name']}...")
            augment_to_target(class_dir, target_per_class)
        return

    for cls in classes:
        name      = cls["name"]
        class_dir = OUTPUT_DIR / name
        class_dir.mkdir(exist_ok=True)

        print(f"\n{'='*60}")
        print(f"Collecting: {name}")
        print(f"{'='*60}")

        # Collect URLs across all queries for this class
        all_urls = []
        for query in cls["queries"]:
            print(f"  Querying: '{query}'")
            per_query_budget = max(1, max_raw_fetch // max(len(cls["queries"]), 1))
            for collection in ["mpx", None]:
                urls = fetch_image_urls(query, cls["modality"], max_results=per_query_budget, collection=collection)
                coll_label = collection or "all"
                print(f"    Collection={coll_label}: {len(urls)} image URLs")
                all_urls.extend(urls)
                time.sleep(SLEEP_BETWEEN)

        # Deduplicate
        all_urls = list(dict.fromkeys(all_urls))
        print(f"  Total unique URLs: {len(all_urls)}")

        # Download
        downloaded = 0
        for i, url in enumerate(all_urls):
            if downloaded >= max_raw_fetch:
                break
            save_path = class_dir / f"raw_{downloaded:04d}.jpg"
            if download_image(url, save_path):
                downloaded += 1
                print(f"  [{downloaded}/{max_raw_fetch}] Downloaded: {save_path.name}")
            time.sleep(SLEEP_BETWEEN)

        print(f"  Raw images downloaded: {downloaded}")

        # Augment up to TARGET_PER_CLASS
        if downloaded > 0:
            print(f"  Augmenting to {target_per_class} images...")
            augment_to_target(class_dir, target_per_class)
        else:
            # ── Fallback: manual curation notice ──────────────────────────────
            print(f"""
  ⚠️  No images auto-downloaded for '{name}'.
  This usually means:
    1. Open-i returned results but MedPix image URLs have moved
       (MedPix migrated to ASNR in 2024 — some older image paths may be dead)
    2. API rate limiting

  MANUAL FALLBACK — do this:
    → Go to https://radiopaedia.org/search?q={name.replace("_", "+")}&lang=us&scope=cases
    → Filter to: Projection: X-ray
    → Download 40-60 case images manually into:
                 datasets/{name}/

  Then re-run with --augment-only to skip downloading and just augment.
""")

    print("\n✅ Done. Dataset structure:")
    for cls in classes:
        class_dir = OUTPUT_DIR / cls["name"]
        count     = len(list(class_dir.glob("*.jpg")))
        print(f"  {cls['name']}: {count} images")

    print(f"\nNext step: merge with your existing Kaggle datasets and build bone_dataset.csv")
    print("Run build_csv.py (see below) to generate the combined CSV for trainMultiModal.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download public X-ray classes from NIH Open-i and augment them")
    parser.add_argument("--augment-only", action="store_true", help="Skip downloads and only augment existing class folders")
    parser.add_argument("--classes", nargs="+", default=None,
                        help="Subset of classes to process. Valid: bone_cancer osteomyelitis pagets_disease normal sprain fracture. osteomyelitis and pagets_disease are auto-added.")
    parser.add_argument("--target-per-class", type=int, default=DEFAULT_TARGET_PER_CLASS,
                        help="Target image count per class after augmentation")
    parser.add_argument("--max-raw-fetch", type=int, default=DEFAULT_MAX_RAW_FETCH,
                        help="Maximum raw downloads to attempt per class before augmentation")
    args = parser.parse_args()
    main(
        selected_classes=args.classes,
        target_per_class=args.target_per_class,
        max_raw_fetch=args.max_raw_fetch,
        augment_only=args.augment_only,
    )
