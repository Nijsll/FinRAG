import asyncio
from time import sleep
from aiohttp import ClientSession
from tqdm.asyncio import tqdm_asyncio
import aiolimiter
import openai
from openai import AsyncOpenAI, OpenAIError
import random


async def _throttled_openai_chat_completion_acreate(
    client: AsyncOpenAI,
    model: str,
    messages,
    temperature: float,
    max_tokens: int,
    top_p: float,
    limiter: aiolimiter.AsyncLimiter,
    n: int = 1,
):
    async with limiter:
        for _ in range(10):
            try:
                return await client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    top_p=top_p,
                    n=n,
                )
            except openai.RateLimitError as e:
                print("Rate limit exceeded, retrying...")
                await asyncio.sleep(random.randint(10, 20))
            except openai.BadRequestError as e:
                print(e)
                return None
            except OpenAIError as e:
                print(e)
                await asyncio.sleep(random.randint(5, 10))
        return None


async def generate_from_openai_chat_completion(
    client,
    messages,
    engine_name: str,
    temperature: float = 1.0,
    max_tokens: int = 2048,
    top_p: float = 1.0,
    requests_per_minute: int = 100,
    n: int = 1,
):

    delay = 60.0 / requests_per_minute
    limiter = aiolimiter.AsyncLimiter(1, delay)

    async_responses = [
        _throttled_openai_chat_completion_acreate(
            client,
            model=engine_name,
            messages=message,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            limiter=limiter,
            n=n,
        )
        for message in messages
    ]

    responses = await tqdm_asyncio.gather(*async_responses)

    outputs = [response.choices[0].message.content for response in responses]

    return outputs