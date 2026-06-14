import json
import os
from datetime import datetime

FILE_PATH = "data/history.json"


def save_history(image_name: str, result: str):
    if not os.path.exists(FILE_PATH):
        with open(FILE_PATH, "w") as f:
            json.dump([], f)

    with open(FILE_PATH, "r") as f:
        data = json.load(f)

    new_entry = {
        "time": datetime.now().isoformat(),
        "image": image_name,
        "result": result
    }

    data.append(new_entry)

    with open(FILE_PATH, "w") as f:
        json.dump(data, f, indent=2)

    return new_entry


def get_history():
    if not os.path.exists(FILE_PATH):
        return []

    with open(FILE_PATH, "r") as f:
        return json.load(f)