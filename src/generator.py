"""Retrieval-augmented answer generation with a deterministic baseline."""

from __future__ import annotations

import re
from typing import Any

from .utils import lexical_overlap_score, normalize_for_match


NO_ANSWER = "文献中未明确提及"
INTENT_MARKERS = {
    "diagnosis": ("什么病", "可能", "为何", "为什么", "病因", "原因", "证候", "属于"),
    "treatment": ("怎么办", "怎么治", "如何治疗", "如何处理", "治疗", "缓解", "用什么"),
    "definition": ("什么是", "何谓", "定义", "叫做"),
}
SENTENCE_MARKERS = {
    "diagnosis": ("由", "因", "属", "证", "病名", "名为", "谓之", "所致"),
    "treatment": ("治", "主之", "宜", "可用", "方", "服", "针", "灸"),
    "definition": ("是指", "称为", "叫做", "名为", "谓之"),
}
EXPLANATION_MARKERS = ("属性：", "者，由", "是指", "病名", "名为", "谓之", "主治")
ANECDOTE_MARKERS = ("一妇人", "一老妇", "王荆公", "参谋", "医案")


def _sentences(text: str) -> list[str]:
    # Classical editions often contain visual line wraps inside one sentence.
    normalized = re.sub(r"\s*\n+\s*", "", text)
    return [
        sentence.strip()
        for sentence in re.split(r"(?<=[。！？；])", normalized)
        if sentence.strip()
    ]


def _question_intents(question: str) -> set[str]:
    return {
        intent
        for intent, markers in INTENT_MARKERS.items()
        if any(marker in question for marker in markers)
    }


def _clean_answer_sentence(sentence: str) -> str:
    """Remove common classical-book headings that leak into extracted answers."""

    cleaned = re.sub(
        r"^卷[一二三四五六七八九十百0-9]+[^。！？；]{0,40}?属性[:：]",
        "",
        sentence,
    )
    return re.sub(r"^属性[:：]", "", cleaned).strip()


def _sentence_score(
    question: str,
    sentence: str,
    intents: set[str],
    document_score: float,
    rank: int,
) -> float:
    """Combine lexical relevance, intent fit, dense relevance, and rank prior."""

    normalized_sentence = normalize_for_match(sentence)
    if len(normalized_sentence) < 8:
        return 0.0
    lexical_score = lexical_overlap_score(question, sentence)
    if lexical_score <= 0:
        return 0.0
    intent_bonus = sum(
        0.08
        for intent in intents
        if any(marker in sentence for marker in SENTENCE_MARKERS[intent])
    )
    explanation_bonus = (
        0.12 if any(marker in sentence for marker in EXPLANATION_MARKERS) else 0.0
    )
    anecdote_penalty = (
        0.10 if any(marker in sentence for marker in ANECDOTE_MARKERS) else 0.0
    )
    length_penalty = 0.08 if len(normalized_sentence) > 260 else 0.0
    rank_prior = 1.0 / (rank + 1)
    return (
        lexical_score * 0.58
        + max(0.0, document_score) * 0.24
        + rank_prior * 0.10
        + intent_bonus
        + explanation_bonus
        - anecdote_penalty
        - length_penalty
    )


class RAGGenerator:
    """Generate grounded answers using a rule baseline and a reusable strict prompt."""

    def __init__(self, max_sentences: int = 1, relative_score_threshold: float = 0.8):
        self.max_sentences = max_sentences
        self.relative_score_threshold = relative_score_threshold

    def build_prompt(self, question: str, retrieved_docs: list[dict[str, Any]]) -> str:
        """Build a strict prompt for a future local model or API integration."""

        context = "\n".join(
            f"{index}. {doc.get('content', '')}"
            for index, doc in enumerate(retrieved_docs, start=1)
        )
        return (
            "你是一个中医文献问答助手。请严格根据给定文献片段回答问题，"
            f"不得使用片段外知识。如果文献中没有明确答案，请回答“{NO_ANSWER}”。"
            "回答应简洁，并说明依据的片段编号。\n\n"
            f"【文献片段】\n{context}\n\n【问题】\n{question}\n\n【回答】"
        )

    def generate(
        self, question: str, retrieved_docs: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Extract up to three query-relevant sentences from the top passages."""

        if not retrieved_docs:
            return {"answer": NO_ANSWER, "evidence": [], "prompt": self.build_prompt(question, [])}

        intents = _question_intents(question)
        candidates: list[tuple[float, int, str, dict[str, Any]]] = []
        for rank, document in enumerate(retrieved_docs[:3]):
            for sentence in _sentences(str(document.get("content", ""))):
                score = _sentence_score(
                    question,
                    sentence,
                    intents,
                    float(document.get("score", 0.0)),
                    rank,
                )
                if score > 0:
                    candidates.append((score, rank, sentence, document))
        candidates.sort(key=lambda item: (-item[0], item[1]))

        selected_sentences: list[str] = []
        evidence: list[dict[str, Any]] = []
        seen_sentences: set[str] = set()
        seen_chunks: set[str] = set()
        best_score = candidates[0][0] if candidates else 0.0
        for score, _, sentence, document in candidates:
            if score < best_score * self.relative_score_threshold:
                break
            if sentence in seen_sentences:
                continue
            cleaned_sentence = _clean_answer_sentence(sentence)
            if not cleaned_sentence:
                continue
            selected_sentences.append(cleaned_sentence)
            seen_sentences.add(sentence)
            chunk_id = str(document.get("chunk_id", ""))
            if chunk_id not in seen_chunks:
                evidence.append(document)
                seen_chunks.add(chunk_id)
            if len(selected_sentences) >= self.max_sentences:
                break

        answer = "".join(selected_sentences) if selected_sentences else NO_ANSWER
        return {
            "answer": answer,
            "evidence": evidence,
            "prompt": self.build_prompt(question, retrieved_docs[:3]),
        }
