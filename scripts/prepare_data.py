"""Prepare the author-defined Flickr30K and Urban1K test sets."""

import hashlib
import json
from pathlib import Path
import zipfile

from PIL import Image
import pyarrow.parquet as parquet


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"


def write_image(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    with Image.open(path) as image:
        image.verify()


def flickr30k():
    annotations = json.loads((RAW / "flickr30k_test.json").read_text(encoding="utf-8"))
    assert len(annotations) == 1000
    expected = {Path(row["image"]).name: row for row in annotations}
    assert len(expected) == 1000
    seen = set()
    image_store = parquet.ParquetFile(RAW / "flickr30k_test.parquet")
    for batch in image_store.iter_batches(batch_size=32, columns=["filename", "image"]):
        for row in batch.to_pylist():
            filename = Path(row["filename"]).name
            if filename not in expected or filename in seen:
                raise ValueError(f"Unexpected or repeated Flickr30K image {filename}")
            write_image(DATA / "flickr30k" / filename, row["image"]["bytes"])
            seen.add(filename)
    if set(expected) != seen:
        raise ValueError("Missing Flickr30K images")
    rows = []
    for filename, annotation in expected.items():
        captions = [text.strip() for text in annotation["caption"]]
        if len(captions) != 5 or not all(captions):
            raise ValueError(f"Invalid captions for {filename}")
        rows.append({"id": Path(filename).stem, "image": "flickr30k/" + filename, "captions": captions})
    return rows


def urban1k():
    rows = []
    with zipfile.ZipFile(RAW / "Urban1k.zip") as archive:
        for index in range(1, 1001):
            text = archive.read(f"Urban1k/caption/{index}.txt").decode("utf-8-sig").splitlines()[0].strip()
            if not text:
                raise ValueError(f"Empty Urban1K caption {index}")
            filename = f"urban1k/{index}.jpg"
            write_image(DATA / filename, archive.read(f"Urban1k/image/{index}.jpg"))
            rows.append({"id": str(index), "image": filename, "captions": [text]})
    return rows


def main():
    for name, prepare in (("flickr30k", flickr30k), ("urban1k", urban1k)):
        rows = prepare()
        manifest = DATA / f"{name}.json"
        manifest.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(name, len(rows), sum(len(row["captions"]) for row in rows), hashlib.sha256(manifest.read_bytes()).hexdigest())
    for file in sorted(RAW.iterdir()):
        if file.is_file() and not file.name.endswith(".part"):
            with file.open("rb") as contents:
                print(file.name, hashlib.file_digest(contents, "sha256").hexdigest())


if __name__ == "__main__":
    main()
