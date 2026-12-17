import re


def anonymize_query(text: str) -> str:
    """Mask supported Malaysian ID and phone formats."""
    text = re.sub(r"\b\d{6}-?\d{2}-?\d{4}\b", "[MYKAD_REDACTED]", text)
    text = re.sub(r"(?:\+?60|0)1[0-9]-?\d{3,4}\s?\d{4}\b", "[MY_PHONE_REDACTED]", text)
    return text
