"""Download raw SQuAD and a local model/tokenizer."""

import argparse
import json
from pathlib import Path
import urllib.request

from transformers import AutoModelForQuestionAnswering, AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).parent / "data")
    parser.add_argument("--model-dir", type=Path, default=Path(__file__).parent / "model")
    parser.add_argument("--revision", default="main")
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    data_path = args.data_dir / "train-v1.1.json"

    DATASET_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json"
    if not data_path.exists():
        temporary = data_path.with_suffix(".download")
        with urllib.request.urlopen(DATASET_URL, timeout=120) as response:
            with temporary.open("wb") as handle:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    handle.write(chunk)
        with temporary.open(encoding="utf-8") as handle:
            if json.load(handle).get("version") != "1.1":
                raise ValueError("Downloaded file is not SQuAD 1.1")
        temporary.replace(data_path)
    args.model_dir.mkdir(parents=True, exist_ok=True)
    model_id = "google-bert/bert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=args.revision, use_fast=True)
    model = AutoModelForQuestionAnswering.from_pretrained(model_id, revision=args.revision)
    
    model.bert.save_pretrained(args.model_dir)
    tokenizer.save_pretrained(args.model_dir)
    provenance = {"model_id": model_id, "revision": args.revision,
                  "resolved_commit": getattr(model.config, "_commit_hash", None),
                  "dataset_url": DATASET_URL}
    (args.model_dir / "source.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print("Raw data: " + str(data_path))
    print("Local model: " + str(args.model_dir))


if __name__ == "__main__":
    main()
