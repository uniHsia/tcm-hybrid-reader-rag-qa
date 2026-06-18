"""End-to-end retrieval and question-answering pipeline."""

from __future__ import annotations

from time import perf_counter
from typing import Any

from .config import DEFAULT_SETTINGS
from .generator import NO_ANSWER, RAGGenerator
from .llm_generator import LLMGenerator
from .reader import QAReader
from .reader_error_analysis import (
    classify_question_type,
    is_invalid_prediction,
    is_reader_friendly_question,
    reader_status,
)
from .retriever import Retriever
from .source_router import is_personal_medical_question


class TCMQAPipeline:
    """Coordinate retrieval, baseline RAG generation, and optional QA reading."""

    def __init__(
        self,
        retriever: Retriever | None = None,
        generator: RAGGenerator | None = None,
        llm_generator: LLMGenerator | None = None,
        reader: QAReader | None = None,
    ) -> None:
        self.retriever = retriever or Retriever(DEFAULT_SETTINGS.index_dir)
        self.generator = generator or RAGGenerator()
        self.llm_generator = llm_generator or LLMGenerator(
            baseline_generator=self.generator
        )
        self.reader = reader or QAReader(DEFAULT_SETTINGS.reader_model)

    @staticmethod
    def _result(
        question: str,
        answer: str,
        mode: str,
        evidence: list[dict[str, Any]],
        started_at: float,
        message: str = "",
        answer_mode_requested: str = "baseline",
        answer_mode_used: str = "baseline",
        structured_answer: dict[str, Any] | None = None,
        safety_notice: str = "",
        fallback_reason: str = "",
        reader_result: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        reader_fields = reader_result or TCMQAPipeline._empty_reader_result("")
        return {
            "question": question,
            "answer": answer,
            "mode": mode,
            "evidence": evidence,
            "latency": round(perf_counter() - started_at, 4),
            "message": message,
            "answer_mode_requested": answer_mode_requested,
            "answer_mode_used": answer_mode_used,
            "structured_answer": structured_answer or {},
            "safety_notice": safety_notice,
            "fallback_reason": fallback_reason,
            **reader_fields,
        }

    @staticmethod
    def _empty_reader_result(message: str) -> dict[str, Any]:
        """Return a stable Reader status block for pipeline results."""

        return {
            "reader_used": False,
            "reader_answer": "",
            "reader_confidence": 0.0,
            "reader_status": "hidden_or_reference_only",
            "reader_question_type": "",
            "reader_is_short_answer_question": False,
            "reader_source_chunk_id": "",
            "reader_source_title": "",
            "reader_source_content": "",
            "reader_message": message,
        }

    @staticmethod
    def _reader_answer(reader: Any, question: str, context: str) -> dict[str, Any]:
        """Call either the new extract_answer API or the old answer API."""

        if hasattr(reader, "extract_answer"):
            return reader.extract_answer(question, context)
        return reader.answer(question, context)

    def _run_reader(
        self,
        question: str,
        evidence: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Run Reader over evidence and choose the highest-confidence span."""

        if not evidence:
            return self._empty_reader_result("没有可供 Reader 抽取的 evidence")

        best: dict[str, Any] | None = None
        errors: list[str] = []
        question_type = classify_question_type(question)
        for document in evidence:
            context = str(document.get("content", ""))
            result = self._reader_answer(self.reader, question, context)
            if result.get("error"):
                errors.append(str(result["error"]))
                continue
            answer = str(result.get("answer", "")).strip()
            if not answer or is_invalid_prediction(answer):
                continue
            confidence = float(result.get("confidence") or 0.0)
            if best is None or confidence > float(best["result"].get("confidence") or 0.0):
                best = {"result": result, "document": document}

        if best is None:
            message = errors[0] if errors else "Reader 未返回有效答案"
            return self._empty_reader_result(message)

        result = best["result"]
        document = best["document"]
        answer = str(result.get("answer", "")).strip()
        confidence = float(result.get("confidence") or 0.0)
        status = reader_status(confidence, answer, question)
        message = ""
        if question_type != "short_answer":
            message = "该问题更适合由 LLM 基于证据进行总结，Reader 结果仅作为局部证据片段。"
        elif status == "weak_candidate":
            message = "Reader 置信度较低，该答案仅作为候选参考。"
        elif status == "hidden_or_reference_only":
            message = "Reader 置信度过低，该结果仅作为证据参考。"
        return {
            "reader_used": True,
            "reader_answer": answer,
            "reader_confidence": confidence,
            "reader_status": status,
            "reader_question_type": question_type,
            "reader_is_short_answer_question": is_reader_friendly_question(question),
            "reader_source_chunk_id": str(document.get("chunk_id", "")),
            "reader_source_title": str(document.get("title", "")),
            "reader_source_content": str(document.get("content", "")),
            "reader_message": message,
        }

    def answer(
        self,
        question: str,
        mode: str = "rag",
        top_k: int = 5,
        score_threshold: float | None = 0.3,
        search_scope: str = "all",
        use_reranker: bool = True,
        answer_mode: str = DEFAULT_SETTINGS.llm_mode,
    ) -> dict[str, Any]:
        """Retrieve evidence and return a unified answer JSON object."""

        started_at = perf_counter()
        question = str(question).strip()
        mode = str(mode).lower().strip()
        answer_mode = str(answer_mode or DEFAULT_SETTINGS.llm_mode).lower().strip()
        if not question:
            return self._result(question, NO_ANSWER, mode, [], started_at, "问题不能为空")
        if mode not in {"rag", "reader"}:
            return self._result(
                question, NO_ANSWER, mode, [], started_at, "mode 仅支持 rag 或 reader"
            )

        try:
            retrieval_top_k = 5 if mode == "rag" and answer_mode == "api" else top_k
            retrieved_docs = self.retriever.search(
                question,
                retrieval_top_k,
                score_threshold,
                search_scope=search_scope,
                use_reranker=use_reranker,
            )
        except Exception as exc:
            return self._result(
                question, NO_ANSWER, mode, [], started_at, f"检索失败: {exc}"
            )
        if not retrieved_docs:
            return self._result(
                question,
                NO_ANSWER,
                mode,
                [],
                started_at,
                "文献库中未检索到足够相关的内容，无法可靠回答该问题。",
            )

        if mode == "rag":
            reader_result = self._run_reader(question, retrieved_docs[:5])
            generated = self.llm_generator.generate(
                question,
                retrieved_docs[:5],
                mode=answer_mode,
                reader_result=reader_result,
            )
            if generated["answer"] == NO_ANSWER:
                message = "检索片段中未发现明确答案"
            elif is_personal_medical_question(question):
                message = (
                    "当前答案仅为文献检索与抽取结果，不能据此进行医疗诊断或自行用药；"
                    "症状持续、加重或伴随其他异常时请及时就医。"
                )
            else:
                message = ""
            if generated.get("fallback_reason"):
                fallback_message = (
                    "LLM 不可用，已自动使用 baseline："
                    f"{generated['fallback_reason']}"
                )
                message = f"{fallback_message}\n{message}".strip()
            return self._result(
                question,
                generated["answer"],
                mode,
                generated["evidence"],
                started_at,
                message,
                answer_mode_requested=generated["answer_mode_requested"],
                answer_mode_used=generated["answer_mode_used"],
                structured_answer=generated["structured_answer"],
                safety_notice=generated["safety_notice"],
                fallback_reason=generated["fallback_reason"],
                reader_result=reader_result,
            )

        reader_result = self._run_reader(question, retrieved_docs[:top_k])
        if (
            not reader_result["reader_used"]
            or reader_result["reader_status"] == "hidden_or_reference_only"
            or not reader_result["reader_is_short_answer_question"]
        ):
            message = reader_result["reader_message"] or "Reader 未返回可作为最终答案的抽取结果"
            return self._result(
                question,
                NO_ANSWER,
                mode,
                retrieved_docs,
                started_at,
                message,
                answer_mode_requested="reader",
                answer_mode_used="reader",
                reader_result=reader_result,
            )
        best_document = next(
            (
                item
                for item in retrieved_docs
                if str(item.get("chunk_id", "")) == reader_result["reader_source_chunk_id"]
            ),
            retrieved_docs[0],
        )
        return self._result(
            question,
            reader_result["reader_answer"] or NO_ANSWER,
            mode,
            [best_document],
            started_at,
            f"Reader confidence: {reader_result['reader_confidence']:.4f}",
            answer_mode_requested="reader",
            answer_mode_used="reader",
            structured_answer={
                "summary": reader_result["reader_answer"] or NO_ANSWER,
                "explanation": "",
                "citations": [1],
                "safety_notice": "",
            },
            reader_result=reader_result,
        )
