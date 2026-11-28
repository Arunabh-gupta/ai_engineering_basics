from pydantic import BaseModel
from models.SourceReference import SourceReference
class AskResponse(BaseModel):
    answer: str
    sources: list[SourceReference]