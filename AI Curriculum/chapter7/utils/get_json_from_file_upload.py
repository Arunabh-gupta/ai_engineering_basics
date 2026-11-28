import json
from typing import Any
from fastapi import HTTPException, UploadFile

async def get_json_from_file_upload(upload: UploadFile) -> Any:
    content = await upload.read()
    try:
        decoded_content = content.decode("utf-8")
        return json.loads(decoded_content)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise HTTPException(status_code=400, detail="Malformed upload: expected valid UTF-8 JSON.") from error
