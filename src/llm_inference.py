import asyncio
from dataclasses import dataclass

import anthropic
from google import genai
from openai import AsyncOpenAI
from tqdm import tqdm

from utils.api_utils import generate_from_openai_chat_completion


@dataclass
class GPTInference:
    model_name: str
    api_key: str
    requests_per_minute: int
    max_tokens: int

    def __post_init__(self):
        self.openai = AsyncOpenAI(api_key=self.api_key)

    def generate_response(self, inputs):
        responses = asyncio.run(generate_from_openai_chat_completion(
            self.openai,
            messages=inputs,
            engine_name=self.model_name,
            max_tokens=self.max_tokens,
            requests_per_minute = self.requests_per_minute
        ))

        return responses

@dataclass
class ClaudeInference:
    model_name: str
    api_key: str
    requests_per_minute: int
    max_tokens: int

    def __post_init__(self):
        self.client = anthropic.Anthropic(api_key=self.api_key)

    def generate_response(self, inputs):
        responses = []
        for message in tqdm(inputs):
            response = self.client.messages.create(
                model=self.model_name,
                max_tokens=self.max_tokens,
                messages=message
            )
            responses.append(response.content)
        return responses


@dataclass
class GeminiInference:
    model_name: str
    api_key: str
    requests_per_minute: int
    max_tokens: int

    def __post_init__(self):
        self.client = genai.Client(api_key=self.api_key)

    def generate_response(self, inputs):
        responses = []
        for message in tqdm(inputs):
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=message,
            )
            responses.append(response.text)
        return responses

@dataclass
class APIInference:
    model_name: str
    api_key: str
    requests_per_minute: int
    max_tokens: int
    api_base: str = "https://api.together.xyz/v1"

    def __post_init__(self):
        self.openai = AsyncOpenAI(base_url=self.api_base, api_key=self.api_key)

    def generate_response(self, inputs):
        responses = asyncio.run(generate_from_openai_chat_completion(
            self.openai,
            messages=inputs, 
            engine_name=self.model_name,
            max_tokens=self.max_tokens,
            requests_per_minute = self.requests_per_minute
        ))

        return responses
    
@dataclass
class VLLMInference:
    model_name: str
    gpu_count: int
    gpu_memory_utilization: float
    max_tokens: int
    max_model_len: int = -1

    def __post_init__(self):
        try:
            import vllm
        except ImportError as error:
            raise RuntimeError(
                "Local model inference requires vLLM. Install the platform-specific "
                "requirements from requirements-vllm.txt on a supported Linux/WSL system."
            ) from error

        self.vllm = vllm
        if 'mistral-small' in self.model_name.lower():
            if self.max_model_len != -1:
                self.llm = self.vllm.LLM(
                    model=self.model_name,
                    tokenizer_mode="mistral",
                    tensor_parallel_size=self.gpu_count,
                    gpu_memory_utilization=self.gpu_memory_utilization,
                    dtype="half",
                    max_model_len=self.max_model_len
                )
            else:
                self.llm = self.vllm.LLM(
                    model=self.model_name,
                    tokenizer_mode="mistral",
                    tensor_parallel_size=self.gpu_count,
                    gpu_memory_utilization=self.gpu_memory_utilization,
                    dtype="half"
                )
            self.sampling_params = self.vllm.SamplingParams(max_tokens=self.max_tokens, temperature=0.15)
        else:
            if self.max_model_len != -1:
                self.llm = self.vllm.LLM(
                    model=self.model_name,
                    tokenizer=self.model_name,
                    tokenizer_mode="auto",
                    tensor_parallel_size=self.gpu_count,
                    gpu_memory_utilization=self.gpu_memory_utilization,
                    dtype="half",
                    max_model_len=self.max_model_len
                )
            else:        
                self.llm = self.vllm.LLM(
                    model=self.model_name,
                    tokenizer=self.model_name,
                    tokenizer_mode="auto",
                    tensor_parallel_size=self.gpu_count,
                    gpu_memory_utilization=self.gpu_memory_utilization,
                    dtype="half"
                )
            self.sampling_params = self.vllm.SamplingParams(max_tokens=self.max_tokens)

    def generate_response(self, inputs):
        if 'mistral-small' in self.model_name.lower():
            responses = self.llm.chat(inputs, sampling_params=self.sampling_params)
        else:
            responses = self.llm.generate(inputs, sampling_params=self.sampling_params)
        responses = [response.outputs[0].text for response in responses]
        return responses
