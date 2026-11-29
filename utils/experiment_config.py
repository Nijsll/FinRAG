"""Shared local configuration, sample selection, and run-manifest helpers."""

import json
import os
import random
from pathlib import Path

from dotenv import load_dotenv


REPOSITORY_ROOT = Path(__file__).resolve().parent.parent


def load_local_environment():
    """Load repository .env values without overriding explicitly set variables."""
    load_dotenv(REPOSITORY_ROOT / ".env", override=False)


def resolve_google_api_key(explicit_key=""):
    """Resolve a Google AI key without including it in logs or run artifacts."""
    load_local_environment()
    return explicit_key or os.getenv("GOOGLE_API_KEY", "")


def parse_example_ids(value):
    """Parse comma-separated IDs; an empty value means no explicit selection."""
    if not value:
        return None
    ids = [part.strip() for part in value.split(",") if part.strip()]
    if not ids:
        raise ValueError("--example_ids was provided but contained no IDs")
    return set(ids)


def select_examples(data, sample_limit=None, example_ids=None, seed=0):
    """Select examples deterministically and return them in source dataset order."""
    if sample_limit is not None and sample_limit < 1:
        raise ValueError("--sample_limit must be a positive integer")

    if example_ids is not None:
        available_ids = {str(item["id"]) for item in data}
        missing_ids = example_ids - available_ids
        if missing_ids:
            raise ValueError(f"Unknown example IDs: {', '.join(sorted(missing_ids))}")
        selected = [item for item in data if str(item["id"]) in example_ids]
    else:
        selected = list(data)

    if sample_limit is not None and len(selected) > sample_limit:
        chooser = random.Random(seed)
        selected_ids = {id(item) for item in chooser.sample(selected, sample_limit)}
        selected = [item for item in selected if id(item) in selected_ids]
    return selected


def write_run_manifest(output_path, configuration, selected_ids, filename="run_manifest.json"):
    """Write non-secret settings and the exact selected IDs for reproducibility."""
    manifest = dict(configuration)
    manifest["selected_example_ids"] = [str(example_id) for example_id in selected_ids]
    manifest["selected_example_count"] = len(selected_ids)
    manifest_path = Path(output_path) / filename
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as manifest_file:
        json.dump(manifest, manifest_file, indent=2)
    return manifest_path

