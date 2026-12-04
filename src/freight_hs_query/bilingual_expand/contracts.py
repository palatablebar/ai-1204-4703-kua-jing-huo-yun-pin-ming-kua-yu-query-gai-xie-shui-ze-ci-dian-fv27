"""M4 公开数据契约：双语扩展配置、扩展词图节点与纪元绑定扩展结果。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ExpansionConfig:
    """双语查询扩展参数（任意参数变化都将改变 config_digest 并触发旧缓存失效）。"""

    max_synonyms_per_term: int = 8
    cross_lingual_decay: float = 0.85
    abbrev_expansion_weight: float = 0.90
    exact_term_weight: float = 1.0
    include_sub_tokens: bool = True
    # 无语面命中英文近义表达的语义补漏召回开关（TRAP-60）
    semantic_recall_enabled: bool = True
    semantic_min_similarity: float = 0.50
    semantic_min_edge_weight: float = 0.60
    semantic_max_matches_per_term: int = 3

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_synonyms_per_term": self.max_synonyms_per_term,
            "cross_lingual_decay": round(float(self.cross_lingual_decay), 6),
            "abbrev_expansion_weight": round(float(self.abbrev_expansion_weight), 6),
            "exact_term_weight": round(float(self.exact_term_weight), 6),
            "include_sub_tokens": self.include_sub_tokens,
            "semantic_recall_enabled": self.semantic_recall_enabled,
            "semantic_min_similarity": round(float(self.semantic_min_similarity), 6),
            "semantic_min_edge_weight": round(float(self.semantic_min_edge_weight), 6),
            "semantic_max_matches_per_term": int(self.semantic_max_matches_per_term),
        }


@dataclass(frozen=True)
class ExpandedTermNode:
    """扩展词图中的单个双语候选词项及其来源与衰减权重。"""

    term: str
    source_term: str
    lang: str
    weight: float
    origin: str
    synset_id: str | None = None
    hs_hints: tuple[str, ...] = field(default_factory=tuple)
    # 该节点所依据同义边的边权（原始词元为 1.0），向下游排位/门控传播
    edge_weight: float = 1.0
    # 语义召回相似度（仅 origin == semantic_recall 时有效，其余为 0.0）
    semantic_similarity: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "term": self.term,
            "source_term": self.source_term,
            "lang": self.lang,
            "weight": round(self.weight, 6),
            "origin": self.origin,
            "synset_id": self.synset_id,
            "hs_hints": list(self.hs_hints),
            "edge_weight": round(self.edge_weight, 6),
            "semantic_similarity": round(self.semantic_similarity, 6),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ExpandedTermNode":
        return cls(
            term=str(payload["term"]),
            source_term=str(payload["source_term"]),
            lang=str(payload["lang"]),
            weight=float(payload["weight"]),
            origin=str(payload["origin"]),
            synset_id=payload.get("synset_id"),
            hs_hints=tuple(str(h) for h in payload.get("hs_hints", [])),
            edge_weight=float(payload.get("edge_weight", 1.0)),
            semantic_similarity=float(payload.get("semantic_similarity", 0.0)),
        )


@dataclass(frozen=True)
class SemanticRecallEvidence:
    """语义补漏通道的单条召回证据，随追踪单可审计回读。"""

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

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "SemanticRecallEvidence":
        return cls(
            query_term=str(payload["query_term"]),
            synset_id=str(payload["synset_id"]),
            matched_term=str(payload["matched_term"]),
            similarity=float(payload["similarity"]),
            edge_weight=float(payload["edge_weight"]),
            chapter_code=str(payload.get("chapter_code", "")),
            hs_hints=tuple(str(h) for h in payload.get("hs_hints", [])),
        )


@dataclass(frozen=True)
class ExpansionLattice:
    """绑定税则纪元与配置指纹的完整双语查询扩展词图。"""

    raw_query: str
    normalized_query: str
    epoch_id: str
    epoch_lock_version: int
    glossary_revision: int
    glossary_digest: str
    config_digest: str
    cache_status: str
    invalidated_entries: int
    nodes: tuple[ExpandedTermNode, ...]
    matched_synsets: tuple[str, ...]
    hs_hint_weights: dict[str, float]
    lexical_terms: tuple[str, ...]
    semantic_evidence: tuple[SemanticRecallEvidence, ...] = ()
    # 词图中任一节点所依据的最低同义边权，向排位/门控传播
    min_edge_weight: float = 1.0

    def weighted_terms(self) -> dict[str, float]:
        """返回去重后的扩展词项最大权重映射，供下游检索打分使用。"""
        weights: dict[str, float] = {}
        for node in self.nodes:
            prev = weights.get(node.term, 0.0)
            if node.weight > prev:
                weights[node.term] = node.weight
        return weights

    def term_edge_weights(self) -> dict[str, float]:
        """返回去重后每个扩展词项的最大同义边权映射，供排位与歧义门控使用。"""
        weights: dict[str, float] = {}
        for node in self.nodes:
            prev = weights.get(node.term, 0.0)
            if node.edge_weight > prev:
                weights[node.term] = node.edge_weight
        return weights

    def semantic_only_terms(self) -> frozenset[str]:
        """返回仅由无语面命中语义补漏通道产出的词项集合。"""
        return frozenset(node.term for node in self.nodes if node.origin == "semantic_recall")

    def semantic_query_terms(self) -> frozenset[str]:
        """返回触发了语义补漏召回的原始查询词元集合。"""
        return frozenset(
            node.source_term for node in self.nodes if node.origin == "semantic_recall"
        )

    def unmatched_original_terms(self) -> frozenset[str]:
        """返回未在词典中产生字面命中、仅能靠语义补漏（或完全无命中）的原始查询词元集合。"""
        literal_triggers = {
            node.source_term
            for node in self.nodes
            if node.origin not in {"original", "semantic_recall"} and node.synset_id is not None
        }
        semantic_triggers = self.semantic_query_terms()
        return frozenset(
            node.term
            for node in self.nodes
            if node.origin == "original"
            and node.term not in literal_triggers
            and node.term in semantic_triggers
        )

    def semantic_support_edge_by_query(self) -> dict[str, float]:
        """返回每个触发语义补漏的原始词元对应的语义支撑边权（取该词元召回边的最小边权）。"""
        support: dict[str, float] = {}
        for node in self.nodes:
            if node.origin != "semantic_recall":
                continue
            prev = support.get(node.source_term, 1.0)
            support[node.source_term] = min(prev, float(node.edge_weight))
        return support

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_query": self.raw_query,
            "normalized_query": self.normalized_query,
            "epoch_id": self.epoch_id,
            "epoch_lock_version": self.epoch_lock_version,
            "glossary_revision": self.glossary_revision,
            "glossary_digest": self.glossary_digest,
            "config_digest": self.config_digest,
            "cache_status": self.cache_status,
            "invalidated_entries": self.invalidated_entries,
            "nodes": [node.to_dict() for node in self.nodes],
            "matched_synsets": list(self.matched_synsets),
            "hs_hint_weights": {k: round(v, 6) for k, v in sorted(self.hs_hint_weights.items())},
            "lexical_terms": list(self.lexical_terms),
            "semantic_evidence": [item.to_dict() for item in self.semantic_evidence],
            "min_edge_weight": round(self.min_edge_weight, 6),
        }

    @classmethod
    def from_cached_payload(
        cls,
        payload: dict[str, Any],
        raw_query: str,
        epoch_lock_version: int,
        cache_status: str,
        invalidated_entries: int = 0,
    ) -> "ExpansionLattice":
        return cls(
            raw_query=raw_query,
            normalized_query=str(payload["normalized_query"]),
            epoch_id=str(payload["epoch_id"]),
            epoch_lock_version=epoch_lock_version,
            glossary_revision=int(payload["glossary_revision"]),
            glossary_digest=str(payload["glossary_digest"]),
            config_digest=str(payload["config_digest"]),
            cache_status=cache_status,
            invalidated_entries=invalidated_entries,
            nodes=tuple(ExpandedTermNode.from_dict(item) for item in payload.get("nodes", [])),
            matched_synsets=tuple(str(s) for s in payload.get("matched_synsets", [])),
            hs_hint_weights={str(k): float(v) for k, v in payload.get("hs_hint_weights", {}).items()},
            lexical_terms=tuple(str(t) for t in payload.get("lexical_terms", [])),
            semantic_evidence=tuple(
                SemanticRecallEvidence.from_dict(item) for item in payload.get("semantic_evidence", [])
            ),
            min_edge_weight=float(payload.get("min_edge_weight", 1.0)),
        )
