from app.llm_client import llm_client
import asyncio
import os
MAX_CONCURRENT_LLM_CALLS = int(
    os.getenv("MAX_CONCURRENT_LLM_CALLS", "3")
)

LLM_SEMAPHORE = asyncio.Semaphore(MAX_CONCURRENT_LLM_CALLS)
async def llm_call(prompt: list[dict], timeout_seconds: float=30.0):
    for attempt in range(3):
        try:
            async with LLM_SEMAPHORE:
                    async with asyncio.timeout(timeout_seconds):
                        response = await llm_client.async_client.chat.completions.create(
                                model=llm_client.config.model,
                                messages=prompt
                            )
                        return response.choices[0].message.content
                    
        except TimeoutError as error:
            if attempt == 2:
                raise TimeoutError(f"LLM call exceeded {timeout_seconds}") from error

            await asyncio.sleep(2**attempt)
    