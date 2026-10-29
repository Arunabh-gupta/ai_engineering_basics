from typing import List, Optional
from pydantic import BaseModel, Field, ValidationError

class Record(BaseModel):
    document_id: str = Field(
        ..., alias="document ID", description="Unique identifier for the document"
    )
    title: str = Field(
        ..., min_length=1, description="Title of the document"
    )
    text: str = Field(
        ..., description="Main text content or body of the document"
    )
    category: str = Field(..., description="Category or classification label")
    embedding: List[float] = Field(
        ..., min_length=1, description="Numerical vector embedding"
    )

    model_config = {
        "populate_by_name": True,
        "extra": "forbid",
    }

vector_store = []
def set_store(data: list[any]):
    global vector_store
    for d in data:
        new_record = Record(
            document_id=d["id"],
            title=d["title"],
            text=d["text"],
            category=d["category"],
            embedding=d["embedding"]
        )
        vector_store.append(new_record)


def add(record: dict):
    try:
        validated_record = Record.model_validate(record)
    except Exception as err:
        print(f"Inside vector_store, add function, validation of incoming record failed. Err: {err}")

    vector_store.append(validated_record)

def count() -> int: 
    return len(vector_store)

def all_records() -> list[Record]:
    return vector_store