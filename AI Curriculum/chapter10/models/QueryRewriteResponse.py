from pydantic import BaseModel, Field


class QueryRewriteResponse(BaseModel):
    queries: list[str] = Field(min_length=1, max_length=3)
