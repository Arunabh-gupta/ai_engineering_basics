from fastapi import UploadFile
from sqlalchemy.ext.asyncio import AsyncSession
import asyncio
import json 
import time
from models.response.analysis_response_dto import AnalysisResponseDto, Classification, EntitiesAndKeyWords, AnalysisError
from models.response.api_response import ApiResponse, build_response
from services.llm_call import llm_call
from uuid import uuid4
from repository.analysis_repository import create_analysis_error, create_analysis_record, get_request
from repository.job_repository import update_request_status
from repository.models import JobRequestStatus
categories = ["technical", "legal", "financial", "news", "literature", "personal", "unknown"]

SUMMARY_SYSTEM_PROMPT = "You are a document analyzer. Help the user to analyze the provided documents."
def create_prompt(system_prompt: str, context: str, query: str):
    user_content = (
            f"<context>\n{context}\n</context>\n\n"
            f"<question>\n{query.strip()}\n</question>"
        )
    return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

async def get_summary(file_text):
    prompt = create_prompt(SUMMARY_SYSTEM_PROMPT, file_text, "Give me a summary of the provided document")
    return await llm_call(prompt)

async def get_entities_and_keywords(file_text):
    prompt = create_prompt(
        SUMMARY_SYSTEM_PROMPT, 
        file_text, 
        'Find all the important entities and keywords from this document in the following format: {"entities": [],"keywords": []}. No need to group by category. Just get the keywords and entities grouped in these lists and do not generate any other text.')
    return await llm_call(prompt)

async def get_document_classification(file_text):
    prompt = create_prompt(
        SUMMARY_SYSTEM_PROMPT, 
        file_text, 
        'Find the category which the provided document belongs to and give a confidence score as well. Provide the response in a json of the following structure {"category": "technical","confidence": 0.91}'
    )

    return await llm_call(prompt)
async def get_document_text(file: UploadFile) -> str:
    """Read a UTF-8 text document from an uploaded file."""
    if file is None or file.file is None:
        raise ValueError("A document file is required.")

    try:
        content = await file.read()
    except Exception as error:
        raise ValueError("Could not read the uploaded file.") from error

    if isinstance(content, str):
        text = content
    else:
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ValueError("Only UTF-8 text files are supported.") from error

    if not text.strip():
        raise ValueError("The uploaded document is empty.")

    return text

async def main(text: str):
    summary_task = asyncio.create_task(get_summary(text))
    entities_and_keywords_task = asyncio.create_task(get_entities_and_keywords(text))
    document_classification_task = asyncio.create_task(get_document_classification(text))
    
    return await asyncio.gather(summary_task, entities_and_keywords_task, document_classification_task, return_exceptions=True)


async def perform_analytics(request_id: str, file: UploadFile, session: AsyncSession) -> ApiResponse[AnalysisResponseDto]:
    start_time = time.perf_counter()
    request = await get_request(session, request_id=request_id)
    text = await get_document_text(file)

    summary, entities_and_keywords, classification = await main(text)
    errors = []

    if isinstance(summary, Exception):
        errors.append(AnalysisError(
            operation="summary",
            message=str(summary)
        ))
        summary = None

    if isinstance(entities_and_keywords, Exception):
        errors.append(AnalysisError(
            operation="entities_and_keywords",
            message=str(entities_and_keywords)
        ))
        entities_and_keywords = None

    if isinstance(classification, Exception):
        errors.append(AnalysisError(
            operation="classification",
            message=str(classification)
        ))
        classification = None
    

    if entities_and_keywords is not None:
        entities_and_keywords = EntitiesAndKeyWords.model_validate(json.loads(entities_and_keywords))

    if classification is not None:
        classification = Classification.model_validate(json.loads(classification))

    response = AnalysisResponseDto(
        summary=summary,
        entities_and_keywords=entities_and_keywords,
        classification=classification,
        errors=errors,
        time_taken=time.perf_counter() - start_time,
    )

    try: 
        status = JobRequestStatus.COMPLETED
        if len(errors) > 0:
            status = JobRequestStatus.PARTIAL
            for error in errors:
                await create_analysis_error(
                    session=session,
                    request_id=request.id, 
                    operation=error.operation,
                    message=error.message
                )

            if len(errors) == 3:
                status = JobRequestStatus.FAILED

        
        
        await update_request_status(
            session=session,
            request_id=request.id,
            status=status
        )

        await create_analysis_record(
            session=session,
            request_id=request.id,
            summary=summary,
            classification_category=classification.category if classification else None,
            classification_confidence=classification.confidence if classification else None,
            keywords=entities_and_keywords.keywords if entities_and_keywords else [],
            entities=entities_and_keywords.entities if entities_and_keywords else [],
            time_taken=time.perf_counter() - start_time
        )

    except Exception as error:
        await session.rollback()

    finally: 
        await session.commit()

    return build_response(
        data=response,
        status=200,
        success=len(errors) == 0,
        duration=response.time_taken,
    )

