import requests

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from config import get_settings


class OpenRouterConfigurationError(RuntimeError):
    pass


class OpenRouterRequestError(RuntimeError):
    pass


class OpenRouterClient:
    def __init__(self, model_name: str | None = None, temperature: float = 0.2, timeout: int = 60) -> None:
        self.settings = get_settings()
        self.model_name = model_name
        self.temperature = temperature
        self.timeout = timeout

    def invoke(self, messages: list[object]) -> object:
        if not self.settings.openrouter_api_key:
            raise OpenRouterConfigurationError(
                "OpenRouter is not configured. Add OPENROUTER_API_KEY to "
                ".streamlit/secrets.toml or Streamlit Community Cloud secrets."
            )
        headers = {"Authorization": f"Bearer {self.settings.openrouter_api_key}", "Content-Type": "application/json"}
        if self.settings.openrouter_http_referer:
            headers["HTTP-Referer"] = self.settings.openrouter_http_referer
        if self.settings.openrouter_app_title:
            headers["X-Title"] = self.settings.openrouter_app_title

        payload_messages = [
            {"role": "system" if isinstance(message, SystemMessage) else "user", "content": str(message.content)}
            for message in messages
        ]
        models = [self.model_name] if self.model_name else self.settings.openrouter_models
        if not models:
            raise OpenRouterConfigurationError("No free OpenRouter model is configured.")
        errors: list[str] = []
        for model in models:
            if not model.endswith(":free"):
                continue
            try:
                response = requests.post(
                    f"{self.settings.openrouter_base_url.rstrip('/')}/chat/completions",
                    headers=headers,
                    json={"model": model, "messages": payload_messages, "temperature": self.temperature},
                    timeout=self.timeout,
                )
            except requests.RequestException as exc:
                errors.append(f"{model}: request failed ({type(exc).__name__})")
                continue
            if response.status_code in (401, 403):
                raise OpenRouterConfigurationError(
                    f"OpenRouter rejected the configured API key (HTTP {response.status_code}). "
                    "Verify it in Streamlit secrets."
                )
            if response.status_code in (400, 404, 429, 503):
                errors.append(f"{model}: HTTP {response.status_code}")
                continue
            if not response.ok:
                errors.append(f"{model}: HTTP {response.status_code}")
                continue
            try:
                data = response.json()
                content = data["choices"][0]["message"]["content"]
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                raise OpenRouterRequestError("OpenRouter returned an unexpected response.") from None
            if not isinstance(content, str) or not content.strip():
                raise OpenRouterRequestError("OpenRouter returned an empty response.")
            return SimpleResponse(content)
        failures = " | ".join(errors) or "No eligible free models were selected"
        raise OpenRouterRequestError(
            f"All configured free OpenRouter models failed. {failures}."
        )

    def __call__(self, messages: list[object]) -> "SimpleResponse":
        return self.invoke(messages)


class SimpleResponse:
    def __init__(self, content: str) -> None:
        self.content = content

class Generator:
    def __init__(self, model_name: str | None = None, temperature: float = 0.2):
        self.model = OpenRouterClient(model_name=model_name, temperature=temperature)

    def generate(self, query: str, context: str, system_prompt: str = "You are a helpful assistant.") -> str:
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"Context: {context}\n\nQuery: {query}")
        ]
        response = self.model.invoke(messages)
        return response.content
    def generate_with_citation(self, query: str, context: str) -> str:
        messages = [
            SystemMessage(content="You are a helpful assistant."),
            HumanMessage(content=f"Context: {context}\n\nQuery: {query}\n\nPlease provide citations for any information you provide.")
        ]
        response = self.model.invoke(messages)
        return response.content
    def generate_with_citation_and_summary(self, query: str, context: str) -> str:
        messages = [
            SystemMessage(content="You are a helpful assistant."),
            HumanMessage(content=f"Context: {context}\n\nQuery: {query}\n\nPlease provide citations for any information you provide and summarize the key points.")
        ]
        response = self.model.invoke(messages)
        return response.content

    def generate_answer(self, query: str, documents: list[Document]) -> str:
        context = "\n\n".join(document.page_content for document in documents)
        return self.generate(query, context)


AnswerGenerator = Generator