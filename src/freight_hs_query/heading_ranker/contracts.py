"""M5 公开数据契约：融合排序配置、税目候选打分明细与检索排序结果。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class RankingConfig:
    """BM25 与双语语义向量的异构融合与归一化参数。"""

    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    rrf_k: float = 60.0
    rrf_weight: float = 0.60
    quantile_weight: float = 0.40
    lexical_channel_weight: float = 0.52
    semantic_channel_weight: float = 0.48
    logit_scale: float = 6.0
    top_k: int = 5
    # 同义边权向排位传播的最大折损（TRAP-63）：最低边权候选的融合分至多被折损该比例
    edge_weight_max_penalty: float = 0.25

    def to_dict(self) -> dict[str, Any]:
        return {
            "bm25_k1": self.bm25_k1,
            "bm25_b": self.bm25_b,
            "rrf_k": self.rrf_k,
            "rrf_weight": self.rrf_weight,
            "quantile_weight": self.quantile_weight,
            "lexical_channel_weight": self.lexical_channel_weight,
            "semantic_channel_weight": self.semantic_channel_weight,
            "logit_scale": self.logit_scale,
            "top_k": self.top_k,
            "edge_weight_max_penalty": round(float(self.edge_weight_max_penalty), 6),
        }


@dataclass(frozen=True)
class HeadingCandidate:
    """单个 HS 税目候选的多通道原始分、分位数/RRF 融合分与数值稳定后验概率。"""

    rank: int
    hs_code: str
    title_zh: str
    title_en: str
    duty_rate: float
    bm25_score: float
    semantic_cosine: float
    lexical_rank: float
    semantic_rank: float
    lexical_quantile: float
    semantic_quantile: float
    fused_score: float
    fused_logit: float
    raw_probability: float
    matched_terms: tuple[str, ...] = field(default_factory=tuple)
    # 支撑该候选的最高同义边权（TRAP-63），原始词元命中为 1.0
    support_edge_weight: float = 1.0
    # 是否仅由无语面命中的语义补漏通道支撑
    semantic_only: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "hs_code": self.hs_code,
            "title_zh": self.title_zh,
            "title_en": self.title_en,
            "duty_rate": self.duty_rate,
            "bm25_score": round(self.bm25_score, 6),
            "semantic_cosine": round(self.semantic_cosine, 6),
            "lexical_rank": round(self.lexical_rank, 4),
            "semantic_rank": round(self.semantic_rank, 4),
            "lexical_quantile": round(self.lexical_quantile, 6),
            "semantic_quantile": round(self.semantic_quantile, 6),
            "fused_score": round(self.fused_score, 6),
            "fused_logit": round(self.fused_logit, 6),
            "raw_probability": round(self.raw_probability, 6),
            "matched_terms": list(self.matched_terms),
            "support_edge_weight": round(self.support_edge_weight, 6),
            "semantic_only": self.semantic_only,
        }


@dataclass(frozen=True)
class RankingResult:
    """绑定税则纪元的 HS 税目候选排序单与信号覆盖统计。"""

    epoch_id: str
    total_headings_evaluated: int
    lexical_coverage: float
    max_bm25_score: float
    max_semantic_cosine: float
    logsumexp_value: float
    candidates: tuple[HeadingCandidate, ...]
    all_logits: tuple[float, ...]
    # 进入排位的全部扩展词项中最低同义边权，向歧义门控传播（TRAP-63/64）
    min_edge_weight: float = 1.0
    # 是否存在仅由语义补漏通道支撑的候选
    has_semantic_only_candidate: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch_id": self.epoch_id,
            "total_headings_evaluated": self.total_headings_evaluated,
            "lexical_coverage": round(self.lexical_coverage, 6),
            "max_bm25_score": round(self.max_bm25_score, 6),
            "max_semantic_cosine": round(self.max_semantic_cosine, 6),
            "logsumexp_value": round(self.logsumexp_value, 6),
            "candidates": [cand.to_dict() for cand in self.candidates],
            "min_edge_weight": round(self.min_edge_weight, 6),
            "has_semantic_only_candidate": self.has_semantic_only_candidate,
        }
