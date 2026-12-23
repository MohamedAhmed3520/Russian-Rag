from dataclasses import dataclass, field

from crewai import LLM

from config import get_settings


@dataclass(frozen=True)
class CrewSettings:
    provider: str
    model: str
    api_key: str = field(repr=False)
    base_url: str
    timeout_seconds: int = 120

    def create_llm(self) -> LLM:
        if not self.api_key:
            raise RuntimeError(
                "CrewAI is not configured. Set CREWAI_API_KEY or OPENROUTER_API_KEY."
            )
        if not self.provider or not self.model:
            raise ValueError("CREWAI_LLM_PROVIDER and CREWAI_LLM_MODEL must not be empty.")
        if self.timeout_seconds <= 0:
            raise ValueError("CREWAI_TIMEOUT_SECONDS must be a positive integer.")
        model = self.model
        if self.provider == "openrouter" and not model.startswith("openrouter/"):
            model = f"openrouter/{model}"
        elif "/" not in model:
            model = f"{self.provider}/{model}"
        kwargs = {
            "model": model,
            "api_key": self.api_key,
            "timeout": self.timeout_seconds,
            "temperature": 0.2,
        }
        if self.base_url:
            kwargs["base_url"] = self.base_url
        return LLM(**kwargs)


def get_crew_settings() -> CrewSettings:
    app_settings = get_settings()
    return CrewSettings(
        provider=app_settings.crewai_llm_provider,
        model=app_settings.crewai_llm_model or app_settings.openrouter_model,
        api_key=app_settings.crewai_api_key or app_settings.openrouter_api_key,
        base_url=app_settings.crewai_base_url or app_settings.openrouter_base_url,
        timeout_seconds=app_settings.crewai_timeout_seconds,
    )
