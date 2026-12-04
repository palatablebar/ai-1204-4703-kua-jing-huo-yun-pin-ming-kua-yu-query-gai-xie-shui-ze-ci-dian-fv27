"""M2 公开数据契约：双语同义边、归并等价类簇与词典版本快照。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SynonymEdge:
    """跨境贸易双语品名同义关系边。"""

    term_a: str
    term_b: str
    lang_a: str = "zh"
    lang_b: str = "en"
    weight: float = 0.95
    hs_hint: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "term_a": self.term_a,
            "term_b": self.term_b,
            "lang_a": self.lang_a,
            "lang_b": self.lang_b,
            "weight": self.weight,
            "hs_hint": self.hs_hint,
        }


@dataclass(frozen=True)
class SynsetMember:
    """等价类中的单个术语成员。"""

    normalized_term: str
    surface_term: str
    lang: str
    # 成员加入等价类所经过同义边的最大边权（原始词元边权为 1.0），用于下游排位与歧义门控
    edge_weight: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "normalized_term": self.normalized_term,
            "surface_term": self.surface_term,
            "lang": self.lang,
            "edge_weight": round(self.edge_weight, 6),
        }


@dataclass(frozen=True)
class SynsetCluster:
    """顺序无关归并产出的多语种同义等价类。"""

    synset_id: str
    canonical_term: str
    members: tuple[SynsetMember, ...]
    hs_hints: tuple[str, ...] = field(default_factory=tuple)
    # 簇内有效同义边的最小边权：决定该簇作为近义证据的可信度下限
    min_edge_weight: float = 1.0
    # 等价类绑定的 HS 章（HS 编码前 2 位）；不同章税目禁止并为同一簇，无提示时为空串
    chapter_code: str = ""

    def member_terms(self) -> tuple[str, ...]:
        return tuple(member.normalized_term for member in self.members)

    def to_dict(self) -> dict[str, Any]:
        return {
            "synset_id": self.synset_id,
            "canonical_term": self.canonical_term,
            "members": [member.to_dict() for member in self.members],
            "hs_hints": list(self.hs_hints),
            "min_edge_weight": round(self.min_edge_weight, 6),
            "chapter_code": self.chapter_code,
        }


@dataclass(frozen=True)
class GlossarySnapshot:
    """绑定税则纪元的词典归并结果与确定性内容指纹。"""

    epoch_id: str
    glossary_revision: int
    glossary_digest: str
    clusters: tuple[SynsetCluster, ...]
    edge_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch_id": self.epoch_id,
            "glossary_revision": self.glossary_revision,
            "glossary_digest": self.glossary_digest,
            "edge_count": self.edge_count,
            "cluster_count": len(self.clusters),
            "clusters": [cluster.to_dict() for cluster in self.clusters],
        }


@dataclass(frozen=True)
class SemanticRecallConfig:
    """无字面重合英文近义表达的语义召回参数（纯标准库可复现，无外部模型依赖）。"""

    enabled: bool = True
    min_similarity: float = 0.50
    min_edge_weight: float = 0.60
    require_zero_literal_overlap: bool = True
    max_matches_per_term: int = 3

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "min_similarity": round(float(self.min_similarity), 6),
            "min_edge_weight": round(float(self.min_edge_weight), 6),
            "require_zero_literal_overlap": self.require_zero_literal_overlap,
            "max_matches_per_term": int(self.max_matches_per_term),
        }


@dataclass(frozen=True)
class SemanticMatch:
    """无语面命中条件下，经语义相似度通道召回的跨语近义等价类证据。"""

    query_term: str
    synset_id: str
    matched_term: str
    similarity: float
    edge_weight: float
    chapter_code: str
    hs_hints: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_term": self.query_term,
            "synset_id": self.synset_id,
            "matched_term": self.matched_term,
            "similarity": round(self.similarity, 6),
            "edge_weight": round(self.edge_weight, 6),
            "chapter_code": self.chapter_code,
            "hs_hints": list(self.hs_hints),
        }
