from typing import List

class QueryWriter:
    def __init__(self, citations: List[str]):
        self.citations = citations

    def write_query(self, query: str) -> str:
        citation_text = "\n".join(self.citations)
        return f"{query}\n\nCitations:\n{citation_text}"