import json
import os
from datetime import datetime


def save_json_list(data: list, output_path: str, metadata: dict | None = None) -> None:
    '''Save {"info": metadata, "data": data}.'''
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump({"info": metadata or {"date_created": datetime.now().isoformat()}, "data": data}, f, indent=4)
    print(f"Saved {len(data)} items to {output_path}")


def load_json_list(input_path: str) -> list:
    with open(input_path) as f:
        return json.load(f)["data"]


def check_if_overwrite(output_path: str, overwrite: bool = False) -> None:
    if os.path.exists(output_path) and not overwrite:
        print(f"{output_path} already exists; pass -ow to overwrite it.")
        exit(1)
