"""Extract all base64-encoded images from Jupyter notebooks.

Saves images to:
  notebook/images/v1/   (from E_commerce.ipynb)
  notebook/images/v2/   (from E_commerce_v2.ipynb)

Existing images already in notebook/images/ are left untouched.
"""

import base64
import json
import re
import sys
from pathlib import Path

NOTEBOOK_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = NOTEBOOK_DIR.parent

NOTEBOOKS = {
    "v1": NOTEBOOK_DIR / "E_commerce.ipynb",
    "v2": NOTEBOOK_DIR / "E_commerce_v2.ipynb",
}

MIME_EXT = {
    "image/png":  ".png",
    "image/jpeg": ".jpg",
    "image/jpg":  ".jpg",
    "image/svg+xml": ".svg",
    "image/gif":  ".gif",
}


def sanitize(text: str, max_len: int = 50) -> str:
    """Turn arbitrary text into a safe filename fragment."""
    text = re.sub(r"[^\w\s-]", "", text)
    text = re.sub(r"[\s_]+", "_", text).strip("_")
    return text[:max_len]


def extract_notebook_images(nb_path: Path, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = nb.get("cells", [])

    saved: list[Path] = []
    img_counter = 0

    for cell_idx, cell in enumerate(cells):
        outputs = cell.get("outputs", [])
        for output in outputs:
            # outputs can be display_data, execute_result, stream, error
            data = output.get("data", {})
            for mime, content in data.items():
                ext = MIME_EXT.get(mime)
                if ext is None:
                    continue

                img_counter += 1

                # Build a descriptive filename
                # Try to get a title from text/plain or image metadata
                title_hint = ""
                plain = data.get("text/plain", "")
                if isinstance(plain, list):
                    plain = "".join(plain)
                if plain and len(plain) < 80:
                    title_hint = "_" + sanitize(plain)

                # Also look at the source of the cell for a title comment
                src = cell.get("source", [])
                if isinstance(src, list):
                    src = "".join(src)
                # Try to find a plt.title or fig.suptitle call
                title_match = re.search(
                    r"(?:plt\.title|suptitle|fig\.suptitle)\s*\(\s*['\"]([^'\"]+)['\"]",
                    src,
                )
                if title_match:
                    title_hint = "_" + sanitize(title_match.group(1))

                fname = f"image_{img_counter:02d}_cell_{cell_idx + 1}{title_hint}{ext}"
                out_path = out_dir / fname

                # Decode and save
                raw = content if isinstance(content, str) else "".join(content)
                try:
                    image_bytes = base64.b64decode(raw)
                except Exception as exc:
                    print(f"  [WARN] Could not decode image {fname}: {exc}")
                    continue

                out_path.write_bytes(image_bytes)
                saved.append(out_path)
                print(f"  Saved: {out_path.relative_to(PROJECT_ROOT)}")

    return saved


def main():
    total = 0
    for version, nb_path in NOTEBOOKS.items():
        if not nb_path.is_file():
            print(f"[SKIP] Notebook not found: {nb_path}")
            continue

        out_dir = NOTEBOOK_DIR / "images" / version
        print(f"\n── {nb_path.name} → images/{version}/")
        saved = extract_notebook_images(nb_path, out_dir)
        print(f"   {len(saved)} image(s) extracted.")
        total += len(saved)

    print(f"\n✅ Done — {total} image(s) total saved to notebook/images/")


if __name__ == "__main__":
    main()
