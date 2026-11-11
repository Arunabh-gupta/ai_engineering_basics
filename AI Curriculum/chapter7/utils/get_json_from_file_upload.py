import json
from typing import Any
from fastapi import UploadFile

async def get_json_from_file_upload(upload: UploadFile) -> Any:
    content = await upload.read()
    return json.loads(content.decode("utf-8"))