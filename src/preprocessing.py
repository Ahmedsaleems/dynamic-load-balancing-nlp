"""Text preprocessing utilities.

The implementation intentionally avoids external NLP corpora downloads so that the
project can run on a normal laptop without NLTK/spaCy model setup. The lemmatizer
is a lightweight rule-based approximation used consistently across all execution
strategies. The research comparison is about execution strategy, not linguistic
state-of-the-art preprocessing quality.
"""

from __future__ import annotations

import re
from typing import Iterable, List

TOKEN_RE = re.compile(r"[a-zA-Z]+(?:'[a-zA-Z]+)?")

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
    "can", "could", "did", "do", "does", "doing", "for", "from", "had", "has",
    "have", "having", "he", "her", "hers", "him", "his", "i", "if", "in", "into",
    "is", "it", "its", "itself", "me", "my", "of", "on", "or", "our", "ours",
    "she", "so", "such", "than", "that", "the", "their", "theirs", "them", "then",
    "there", "these", "they", "this", "those", "to", "too", "was", "we", "were",
    "what", "when", "where", "which", "while", "who", "whom", "why", "will", "with",
    "you", "your", "yours", "not", "no", "very", "just", "about", "after", "before",
    "again", "once", "only", "own", "same", "some", "more", "most", "other", "over",
    "under", "up", "down", "out", "off", "through", "during", "between", "because",
}


def simple_lemmatize(token: str) -> str:
    """A small deterministic lemmatizer/stem-like normalizer.

    This is not intended to replace WordNet or spaCy. It is used here to keep the
    experiment reproducible and dependency-light while still including a
    normalization stage comparable to lemmatization.
    """
    if len(token) <= 3:
        return token

    irregular = {
        "children": "child",
        "men": "man",
        "women": "woman",
        "movies": "movie",
        "stories": "story",
        "better": "good",
        "best": "good",
        "worse": "bad",
        "worst": "bad",
    }
    if token in irregular:
        return irregular[token]

    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("ing") and len(token) > 5:
        base = token[:-3]
        if len(base) > 2 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if token.endswith("ed") and len(token) > 4:
        base = token[:-2]
        if len(base) > 2 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if token.endswith("es") and len(token) > 4:
        return token[:-2]
    if token.endswith("s") and len(token) > 4:
        return token[:-1]
    return token


def preprocess_text(text: str) -> str:
    """Preprocess one document and return a whitespace-joined token string."""
    if text is None:
        text = ""
    text = str(text).lower()
    tokens = TOKEN_RE.findall(text)
    cleaned = [simple_lemmatize(tok) for tok in tokens if tok not in STOPWORDS]
    return " ".join(cleaned)


def preprocess_batch(texts: Iterable[str]) -> List[str]:
    """Preprocess a batch of documents."""
    return [preprocess_text(text) for text in texts]
