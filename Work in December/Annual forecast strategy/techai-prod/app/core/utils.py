import json
from app.config import DATA_PREFIX

async def write_data(data):
    chunk = {"type": f"data-{data['type']}", "data": data.get("data", {})}
    if data.get("id"):
        chunk["id"] = data["id"]
    yield f"{DATA_PREFIX}{json.dumps(chunk)}\n\n"
