from dataclasses import dataclass, field
import os
import time
from typing import Any, Dict, Optional

from dotenv import load_dotenv
import requests


@dataclass
class LLMResponse:
    text: str
    provider: str
    model: str
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    raw_usage: Dict[str, Any] = field(default_factory=dict)


class LLMClient:
    """Gemini, Groq, OpenAI ve Ollama için tek tip LLM istemcisi."""

    def __init__(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: int = 60,
    ) -> None:
        load_dotenv()
        self.provider = (provider or os.getenv("LLM_PROVIDER", "gemini")).strip().lower()
        self.model = (model or os.getenv("LLM_MODEL", "")).strip()
        self.api_key = (api_key or os.getenv("LLM_API_KEY", "")).strip()
        self.custom_base_url = os.getenv("LLM_BASE_URL", "").strip()
        self.ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        self.timeout = timeout

        if self.provider not in {"gemini", "groq", "openai", "ollama"}:
            raise ValueError(
                f"Desteklenmeyen LLM_PROVIDER='{self.provider}'. "
                "Geçerli değerler: gemini, groq, openai, ollama."
            )
        if not self.model:
            raise ValueError("LLM_MODEL ortam değişkeni .env dosyasında tanımlı olmalıdır.")
        if self.provider != "ollama" and not self.api_key:
            raise ValueError(
                f"LLM_PROVIDER='{self.provider}' için .env içinde LLM_API_KEY gereklidir."
            )

    def generate(
        self,
        user_prompt: str,
        system_prompt: str = "",
        temperature: float = 0.2,
        json_mode: bool = False,
    ) -> LLMResponse:
        start = time.perf_counter()

        if self.provider == "gemini":
            text, usage = self._call_gemini(user_prompt, system_prompt, temperature, json_mode)
            prompt_tokens = int(usage.get("promptTokenCount", 0))
            completion_tokens = int(usage.get("candidatesTokenCount", 0))
            total_tokens = int(usage.get("totalTokenCount", prompt_tokens + completion_tokens))
        else:
            text, usage = self._call_openai_compatible(
                user_prompt, system_prompt, temperature, json_mode
            )
            prompt_tokens = int(usage.get("prompt_tokens", 0))
            completion_tokens = int(usage.get("completion_tokens", 0))
            total_tokens = int(usage.get("total_tokens", prompt_tokens + completion_tokens))

        latency_ms = round((time.perf_counter() - start) * 1000, 1)
        return LLMResponse(
            text=text,
            provider=self.provider,
            model=self.model,
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            raw_usage=usage,
        )

    def _call_gemini(
        self,
        user_prompt: str,
        system_prompt: str,
        temperature: float,
        json_mode: bool,
    ) -> tuple[str, Dict[str, Any]]:
        url = self.custom_base_url or (
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        )
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }
        generation_config: Dict[str, Any] = {"temperature": temperature}
        if json_mode:
            generation_config["responseMimeType"] = "application/json"

        payload: Dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": generation_config,
        }
        if system_prompt.strip():
            payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}

        response = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
        self._raise_clean_error(response)
        data = response.json()

        candidates = data.get("candidates", [])
        if not candidates:
            raise RuntimeError(f"Gemini boş yanıt döndürdü: {data.get('promptFeedback', data)}")

        parts = candidates[0].get("content", {}).get("parts", [])
        text = "".join(part.get("text", "") for part in parts).strip()
        return text, data.get("usageMetadata", {})

    def _call_openai_compatible(
        self,
        user_prompt: str,
        system_prompt: str,
        temperature: float,
        json_mode: bool,
    ) -> tuple[str, Dict[str, Any]]:
        default_urls = {
            "openai": "https://api.openai.com/v1/chat/completions",
            "groq": "https://api.groq.com/openai/v1/chat/completions",
            "ollama": f"{self.ollama_base_url}/v1/chat/completions",
        }
        url = self.custom_base_url or default_urls[self.provider]
        headers = {"Content-Type": "application/json"}
        if self.provider != "ollama":
            headers["Authorization"] = f"Bearer {self.api_key}"

        messages = []
        if system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        response = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
        self._raise_clean_error(response)
        data = response.json()

        choices = data.get("choices", [])
        if not choices:
            raise RuntimeError(f"{self.provider} boş yanıt döndürdü.")

        text = str(choices[0].get("message", {}).get("content", "")).strip()
        return text, data.get("usage", {})

    def _raise_clean_error(self, response: requests.Response) -> None:
        if response.ok:
            return
        detail = response.text[:400]
        if self.api_key:
            detail = detail.replace(self.api_key, "***")
        raise RuntimeError(f"LLM API hatası ({self.provider}, HTTP {response.status_code}): {detail}")
