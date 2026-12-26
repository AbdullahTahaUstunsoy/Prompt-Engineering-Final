from dataclasses import dataclass, field
import os
import random
import sys
import time
from typing import Any, Dict, Optional

from dotenv import load_dotenv
import requests

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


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
    retries: int = 0


class LLMClient:
    """Gemini, Groq, OpenAI ve Ollama için tek tip LLM istemcisi."""

    def __init__(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: int = 60,
        max_retries: int = 4,
        retry_base_delay: float = 2.0,
    ) -> None:
        load_dotenv()
        self.provider = (provider or os.getenv("LLM_PROVIDER", "gemini")).strip().lower()
        self.model = (model or os.getenv("LLM_MODEL", "")).strip()
        self.api_key = (api_key or os.getenv("LLM_API_KEY", "")).strip()
        self.custom_base_url = os.getenv("LLM_BASE_URL", "").strip()
        self.ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        self.timeout = timeout
        self.max_retries = max(0, max_retries)
        self.retry_base_delay = max(0.5, retry_base_delay)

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
        if self.provider == "gemini":
            text, usage, latency_ms, retries = self._call_gemini(
                user_prompt, system_prompt, temperature, json_mode
            )
            prompt_tokens = int(usage.get("promptTokenCount", 0))
            completion_tokens = int(usage.get("candidatesTokenCount", 0))
            total_tokens = int(usage.get("totalTokenCount", prompt_tokens + completion_tokens))
        else:
            text, usage, latency_ms, retries = self._call_openai_compatible(
                user_prompt, system_prompt, temperature, json_mode
            )
            prompt_tokens = int(usage.get("prompt_tokens", 0))
            completion_tokens = int(usage.get("completion_tokens", 0))
            total_tokens = int(usage.get("total_tokens", prompt_tokens + completion_tokens))

        return LLMResponse(
            text=text,
            provider=self.provider,
            model=self.model,
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            raw_usage=usage,
            retries=retries,
        )

    def _compute_backoff(self, attempt: int, response: Optional[requests.Response] = None) -> float:
        if response is not None:
            retry_after = response.headers.get("Retry-After")
            if retry_after:
                try:
                    return min(30.0, max(0.5, float(retry_after)))
                except ValueError:
                    pass
        base = min(25.0, self.retry_base_delay * (2 ** attempt))
        return round(base + random.uniform(0.0, 0.8), 2)

    def _post_with_retry(
        self,
        url: str,
        headers: Dict[str, str],
        payload: Dict[str, Any],
    ) -> tuple[requests.Response, float, int]:
        for attempt in range(self.max_retries + 1):
            req_start = time.perf_counter()
            try:
                response = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
                if attempt < self.max_retries:
                    delay = self._compute_backoff(attempt)
                    print(
                        f"[LLMClient] Ağ/zaman aşımı ({type(exc).__name__}), "
                        f"{delay}s sonra tekrar denenecek ({attempt + 1}/{self.max_retries})...",
                        file=sys.stderr,
                    )
                    time.sleep(delay)
                    continue
                detail = str(exc)
                if self.api_key:
                    detail = detail.replace(self.api_key, "***")
                raise RuntimeError(
                    f"LLM bağlantı hatası ({self.provider}, {self.max_retries} tekrar sonrası): {detail}"
                ) from exc

            latency_ms = round((time.perf_counter() - req_start) * 1000, 1)
            if response.ok:
                return response, latency_ms, attempt

            if response.status_code in RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                delay = self._compute_backoff(attempt, response)
                print(
                    f"[LLMClient] Geçici HTTP {response.status_code}, "
                    f"{delay}s sonra tekrar denenecek ({attempt + 1}/{self.max_retries})...",
                    file=sys.stderr,
                )
                time.sleep(delay)
                continue

            self._raise_clean_error(response)

        raise RuntimeError(f"LLM isteği beklenmedik şekilde sonlandı ({self.provider}).")

    def _call_gemini(
        self,
        user_prompt: str,
        system_prompt: str,
        temperature: float,
        json_mode: bool,
    ) -> tuple[str, Dict[str, Any], float, int]:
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

        response, latency_ms, retries = self._post_with_retry(url, headers, payload)
        data = response.json()

        candidates = data.get("candidates", [])
        if not candidates:
            raise RuntimeError(f"Gemini boş yanıt döndürdü: {data.get('promptFeedback', data)}")

        parts = candidates[0].get("content", {}).get("parts", [])
        text = "".join(part.get("text", "") for part in parts).strip()
        return text, data.get("usageMetadata", {}), latency_ms, retries

    def _call_openai_compatible(
        self,
        user_prompt: str,
        system_prompt: str,
        temperature: float,
        json_mode: bool,
    ) -> tuple[str, Dict[str, Any], float, int]:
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

        response, latency_ms, retries = self._post_with_retry(url, headers, payload)
        data = response.json()

        choices = data.get("choices", [])
        if not choices:
            raise RuntimeError(f"{self.provider} boş yanıt döndürdü.")

        text = str(choices[0].get("message", {}).get("content", "")).strip()
        return text, data.get("usage", {}), latency_ms, retries

    def _raise_clean_error(self, response: requests.Response) -> None:
        if response.ok:
            return
        detail = response.text[:400]
        if self.api_key:
            detail = detail.replace(self.api_key, "***")
        raise RuntimeError(f"LLM API hatası ({self.provider}, HTTP {response.status_code}): {detail}")
