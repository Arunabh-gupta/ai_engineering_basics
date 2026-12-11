import asyncio
from app.llm_client import llm_client
async def llm_call(prompt: list[dict]):
    response = await llm_client.async_client.chat.completions.create(
        model=llm_client.config.model,
        messages=prompt
    )

    return response

async def main():
    # summary_task = 
    ...