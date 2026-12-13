from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from models.response.api_response import build_response


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content=build_response(
                data={"errors": exc.errors()},
                status=422,
                success=False,
            ).model_dump(mode="json"),
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request,
        exc: Exception,
    ) -> JSONResponse:
        # Keep internal exception details out of the client response.
        return JSONResponse(
            status_code=500,
            content=build_response(
                data={"error": "Internal server error"},
                status=500,
                success=False,
            ).model_dump(mode="json"),
        )

    @app.exception_handler(ValueError)
    async def value_error_handler(
        request: Request,
        exc: ValueError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=400,
            content=build_response(
                data={"error": str(exc)},
                status=400,
                success=False,
            ).model_dump(mode="json"),
        )
