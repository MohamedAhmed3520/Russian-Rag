import logging

logger = logging.getLogger(__name__)


def duckduckgo_search(query: str, max_results: int = 5) -> list[dict[str, str]]:
    try:
        from ddgs import DDGS
    except ModuleNotFoundError:
        logger.warning("DuckDuckGo package is not installed")
        return []
    try:
        with DDGS() as search:
            results = search.text(query, max_results=max_results)
        return [
            {
                "title": str(item.get("title", "")),
                "url": str(item.get("href", "")),
                "snippet": str(item.get("body", "")),
            }
            for item in results
        ]
    except Exception as exc:
        logger.warning("Web search failed: %s", exc)
        return []
