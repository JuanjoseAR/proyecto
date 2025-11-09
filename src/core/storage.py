# src/core/storage.py
import json, os
from datetime import datetime

METADATA = "assets/metadata.json"

def load_metadata():
    if not os.path.exists(METADATA):
        return {"scenes": []}
    with open(METADATA, "r") as f:
        return json.load(f)

def save_metadata(data):
    os.makedirs(os.path.dirname(METADATA), exist_ok=True)
    with open(METADATA, "w") as f:
        json.dump(data, f, indent=2, default=str)

def add_scene_record(record):
    m = load_metadata()
    m["scenes"].append(record)
    save_metadata(m)
