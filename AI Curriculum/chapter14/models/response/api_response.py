from __future__ import annotations

from typing import Generic, TypeVar

from pydantic import BaseModel, Field


DataT = TypeVar("DataT")


class ResponseMeta(BaseModel):
    duration: float | None = Field(default=None, ge=0.0)
    success: bool
    status: int


class ApiResponse(BaseModel, Generic[DataT]):
    meta: ResponseMeta
    data: DataT | None = None


def build_response(
    data: DataT | None,
    *,
    status: int,
    success: bool,
    duration: float | None = None,
) -> ApiResponse[DataT]:
    return ApiResponse(
        meta=ResponseMeta(
            duration=duration,
            success=success,
            status=status,
        ),
        data=data,
    )
