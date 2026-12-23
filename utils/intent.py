GRAMMAR_TERMS = (
    "grammar", "граммат", "падеж", "case", "verb", "глагол", "noun", "существительное",
    "adjective", "прилагательное", "tense", "время", "ending", "окончани", "исправ",
    "correct", "sentence", "предложени", "genitive", "родительн", "accusative", "винительн",
    "dative", "дательн", "instrumental", "творительн", "prepositional", "предложн",
    "declension", "conjugation", "aspect", "вид глагола",
)
VOCABULARY_TERMS = (
    "word", "слово", "vocabulary", "лексик", "translate", "перевод", "synonym", "синоним",
    "antonym", "антоним", "разница", "difference", "meaning", "значит",
)
CONVERSATION_TERMS = (
    "conversation", "разговор", "roleplay", "role-play", "сценар", "dialog", "диалог",
    "practice speaking", "говорим", "поговор",
)
ASSESSMENT_TERMS = (
    "quiz", "test", "assessment", "упражн", "exercise", "вопрос", "score", "оцени",
    "evaluate", "провер", "generate", "создай",
)


def classify_intent(text: str) -> list[str]:
    lowered = text.lower()
    routes: list[str] = []
    if any(term in lowered for term in GRAMMAR_TERMS):
        routes.append("grammar")
    if any(term in lowered for term in VOCABULARY_TERMS):
        routes.append("vocabulary")
    if any(term in lowered for term in CONVERSATION_TERMS):
        routes.append("conversation")
    if any(term in lowered for term in ASSESSMENT_TERMS):
        routes.append("assessment")
    if not routes:
        routes.append("grammar")
    if "grammar" in routes and "assessment" in routes:
        routes = [route for route in routes if route != "assessment"] + ["assessment"]
    return list(dict.fromkeys(routes))[:4]
