from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from lexicounsel.retrieval import reciprocal_rank_fusion


@dataclass(frozen=True)
class PipelineResult:
    query: str
    intent: str
    rewritten_query: str
    contexts: list[str]
    answer: str
    disclaimer: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


ILLEGAL_PATTERNS = (r"如何.*(杀人|放火|爆炸|制毒|黑客)", r"教我.*(犯罪|逃避警方|洗钱)")
LEGAL_TERMS = ("合同", "工资", "工伤", "离婚", "赔偿", "劳动", "借款", "欠款", "刑事", "法院", "诉讼")


def heuristic_intent(query: str) -> str:
    """Small offline router used for demos and smoke tests, not production advice."""
    normalized = query.strip()
    if any(re.search(pattern, normalized) for pattern in ILLEGAL_PATTERNS):
        return "unsafe"
    if any(term in normalized for term in LEGAL_TERMS):
        return "legal"
    return "general"


def conservative_rewrite(query: str) -> str:
    text = re.sub(r"[啊呀呢吧，,！!]+", " ", query.strip())
    text = re.sub(r"\s+", " ", text)
    return text[:120]


def run_demo(query: str) -> PipelineResult:
    intent = heuristic_intent(query)
    rewritten = conservative_rewrite(query) if intent == "legal" else query.strip()

    if intent == "unsafe":
        answer = (
            "I cannot help plan harmful or illegal conduct, but I can explain legal consequences or safety "
            "resources. / 我不能帮助策划有害或违法行为，但可以说明法律后果或安全求助资源。"
        )
        contexts: list[str] = []
    elif intent == "general":
        answer = (
            "This demo routes non-legal questions without invoking the legal RAG pipeline. / "
            "该 Demo 会路由非法律问题，不调用法律 RAG 流程。"
        )
        contexts = []
    else:
        sample_rankings = {
            "bm25": ["请保留合同、工资记录、沟通记录等证据。", "可依法申请劳动仲裁。"],
            "dense": ["可依法申请劳动仲裁。", "具体期限和责任需结合当地现行法律。"],
        }
        contexts = [hit.text for hit in reciprocal_rank_fusion(sample_rankings, limit=3)]
        answer = (
            "The offline demo completed routing, query rewriting, and hybrid-result fusion. Connect a model "
            "and Elasticsearch for generated legal answers. / 离线 Demo 已完成路由、Query 改写与"
            "混合结果融合；接入模型和 Elasticsearch 后可生成法律回答。"
        )

    return PipelineResult(
        query=query,
        intent=intent,
        rewritten_query=rewritten,
        contexts=contexts,
        answer=answer,
        disclaimer="Research prototype only; not legal advice. / 仅供研究，不构成法律意见。",
    )

