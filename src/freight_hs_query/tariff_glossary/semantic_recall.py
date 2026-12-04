"""无语面重合英文近义表达的确定性语义召回引擎（TRAP-60，纯标准库、零外部模型）。"""

from __future__ import annotations

import re
from collections import Counter
from typing import Iterable

from freight_hs_query.tariff_glossary.contracts import (
    SemanticMatch,
    SemanticRecallConfig,
    SynsetCluster,
)

# 仅对拉丁字母英文词元启用语义近义召回；CJK、纯数字/规格不进入该通道
LATIN_TOKEN_RE = re.compile(r"[a-z][a-z0-9+\-]*")
# 英文近义改写中的高频泛化功能词，单独出现时区分度极低，召回时降权
GENERIC_EN_TOKENS = frozenset(
    {
        "the", "a", "an", "of", "for", "and", "or", "with", "to", "in", "on",
        "part", "parts", "device", "unit", "item", "type", "general", "other",
        "used", "use", "new", "quality", "industrial",
    }
)
# 跨境贸易报关品名领域内的确定性英语近义关联词族（纯标准库、可审计、无外部模型依赖）。
# 词族仅表达“可互换近义”，最终税则归属仍由等价类 hs_hints 的税则章约束兜底。
DOMAIN_SYNONYM_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"battery", "cell", "accumulator", "pack"}),
    frozenset({"screw", "bolt", "fastener", "rivet"}),
    frozenset({"inverter", "converter", "transformer"}),
    frozenset({"shirt", "tee", "garment", "vest"}),
    frozenset({"fan", "blower", "cooler"}),
    frozenset({"transceiver", "module", "transmitter", "receiver"}),
    frozenset({"forceps", "clamp", "plier", "tweezer"}),
    frozenset({"lining", "pad", "brake"}),
    frozenset({"bottle", "container", "carboy", "flask"}),
    frozenset({"chip", "circuit", "microcontroller", "processor", "controller"}),
    frozenset({"computer", "laptop", "notebook"}),
    frozenset({"photocell", "wafer"}),
)
# 单个领域词族命中给出的近义亲和度上限
AFFINITY_SCORE = 0.85
_TOKEN_TO_GROUPS: dict[str, tuple[int, ...]] = {}
for _idx, _group in enumerate(DOMAIN_SYNONYM_GROUPS):
    for _token in _group:
        _TOKEN_TO_GROUPS.setdefault(_token, () + (_idx,))


def _domain_affinity(query_term: str, dict_term: str) -> float:
    """基于领域关联词族计算两个英文术语的近义亲和度（无字面重合时的核心语义信号）。"""
    q_tokens = set(_latin_tokens(query_term))
    d_tokens = set(_latin_tokens(dict_term))
    best = 0.0
    for q_tok in q_tokens:
        q_groups = _TOKEN_TO_GROUPS.get(q_tok, ())
        if not q_groups:
            continue
        for d_tok in d_tokens:
            if q_tok == d_tok:
                continue
            if set(q_groups) & set(_TOKEN_TO_GROUPS.get(d_tok, ())):
                best = max(best, AFFINITY_SCORE)
    return best


def _latin_tokens(term: str) -> list[str]:
    return [tok for tok in LATIN_TOKEN_RE.findall(term.casefold()) if len(tok) >= 2]


def _char_bigrams(term: str) -> Counter[str]:
    compact = re.sub(r"[^a-z0-9]", "", term.casefold())
    if len(compact) < 2:
        return Counter()
    return Counter(compact[i : i + 2] for i in range(len(compact) - 1))


def _counter_cosine(left: Counter[str], right: Counter[str]) -> float:
    if not left or not right:
        return 0.0
    common = set(left) & set(right)
    if not common:
        return 0.0
    dot = sum(left[k] * right[k] for k in common)
    norm_l = sum(v * v for v in left.values()) ** 0.5
    norm_r = sum(v * v for v in right.values()) ** 0.5
    if norm_l <= 1e-12 or norm_r <= 1e-12:
        return 0.0
    return max(0.0, min(1.0, dot / (norm_l * norm_r)))


def _jaccard(left: Iterable[str], right: Iterable[str]) -> float:
    set_l = set(left)
    set_r = set(right)
    if not set_l or not set_r:
        return 0.0
    inter = len(set_l & set_r)
    union = len(set_l | set_r)
    return inter / union if union else 0.0


def semantic_similarity(query_term: str, dict_term: str) -> float:
    """计算两个英文术语的确定性语义近邻相似度 [0, 1]。

    融合三类纯标准库信号，避免对外部嵌入模型的依赖：
    - 词干化词元集合的 Jaccard 覆盖（捕捉 power cell/electric cell 类近义改写）；
    - 词元二元语法（token bigram）余弦（捕捉词序重排的短语近义）；
    - 字符二元语法余弦（捕捉拼写变体与同根词）。
    """
    q_tokens = _latin_tokens(query_term)
    d_tokens = _latin_tokens(dict_term)
    if not q_tokens or not d_tokens:
        return 0.0

    token_jaccard = _jaccard(q_tokens, d_tokens)

    q_bigrams = list(zip(q_tokens, q_tokens[1:]))
    d_bigrams = list(zip(d_tokens, d_tokens[1:]))
    bigram_overlap = _jaccard((" ".join(p) for p in q_bigrams), (" ".join(p) for p in d_bigrams))

    char_sim = _counter_cosine(_char_bigrams(query_term), _char_bigrams(dict_term))

    # 区分度修正：查询与词典术语共享的非泛化词元越多，近义可信度越高
    q_content = {t for t in q_tokens if t not in GENERIC_EN_TOKENS}
    d_content = {t for t in d_tokens if t not in GENERIC_EN_TOKENS}
    content_overlap = _jaccard(q_content, d_content) if q_content and d_content else token_jaccard

    # 领域关联词族亲和度：捕捉 battery/cell、screw/bolt 等无语面重合的贸易近义改写
    affinity = _domain_affinity(query_term, dict_term)
    string_score = (
        0.40 * token_jaccard
        + 0.20 * bigram_overlap
        + 0.25 * char_sim
        + 0.15 * content_overlap
    )
    if affinity > 0.0:
        score = 0.60 * affinity + 0.40 * string_score
    else:
        score = string_score
    return max(0.0, min(1.0, score))


def has_literal_overlap(query_term: str, dict_term: str) -> bool:
    """判定两个英文术语是否存在字面重合（共享词元或子串包含）。"""
    q_tokens = set(_latin_tokens(query_term))
    d_tokens = set(_latin_tokens(dict_term))
    if q_tokens & d_tokens:
        return True
    q_compact = re.sub(r"[^a-z0-9]", "", query_term.casefold())
    d_compact = re.sub(r"[^a-z0-9]", "", dict_term.casefold())
    if len(q_compact) >= 3 and len(d_compact) >= 3:
        if q_compact in d_compact or d_compact in q_compact:
            return True
    return False


class SemanticRecallEngine:
    """在词表未收录、且无字面重合时，按相似度阈值召回跨语近义等价类。"""

    def __init__(self, config: SemanticRecallConfig | None = None) -> None:
        self.config = config or SemanticRecallConfig()

    def recall(
        self,
        query_terms: tuple[str, ...],
        clusters: tuple[SynsetCluster, ...],
        literal_matched_terms: set[str],
    ) -> list[SemanticMatch]:
        """对未产生任何字面命中的英文词元执行语义近邻召回。

        - 仅处理拉丁字母英文词元，且该词元未被词面/子串通道命中（语义通道补漏，不重复加分）；
        - 候选簇的最小边权必须达到 ``min_edge_weight``，低边权簇不得借语义通道混入；
        - 每个查询词元按相似度降序保留至多 ``max_matches_per_term`` 个跨语候选。
        """
        if not self.config.enabled:
            return []

        # 预构建英文成员 -> 所属簇索引（同一簇内英文成员共享簇边权下限）
        english_index: list[tuple[str, SynsetCluster]] = []
        for cluster in clusters:
            if cluster.min_edge_weight < float(self.config.min_edge_weight):
                continue
            for member in cluster.members:
                if member.lang == "en":
                    english_index.append((member.normalized_term, cluster))

        matches: list[SemanticMatch] = []
        seen_pairs: set[tuple[str, str]] = set()
        for query_term in query_terms:
            norm_q = query_term.strip().casefold()
            if not norm_q or not _latin_tokens(norm_q):
                continue
            # 已有字面命中的词元不再走语义补漏通道
            if norm_q in literal_matched_terms:
                continue

            scored: list[tuple[float, str, SynsetCluster]] = []
            for dict_term, cluster in english_index:
                if self.config.require_zero_literal_overlap and has_literal_overlap(norm_q, dict_term):
                    continue
                sim = semantic_similarity(norm_q, dict_term)
                if sim + 1e-12 < float(self.config.min_similarity):
                    continue
                scored.append((sim, dict_term, cluster))

            scored.sort(key=lambda item: (-item[0], item[1], item[2].synset_id))
            for sim, dict_term, cluster in scored[: int(self.config.max_matches_per_term)]:
                pair = (norm_q, cluster.synset_id)
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                matches.append(
                    SemanticMatch(
                        query_term=norm_q,
                        synset_id=cluster.synset_id,
                        matched_term=dict_term,
                        similarity=sim,
                        edge_weight=cluster.min_edge_weight,
                        chapter_code=cluster.chapter_code,
                        hs_hints=cluster.hs_hints,
                    )
                )
        matches.sort(key=lambda m: (-m.similarity, m.query_term, m.synset_id))
        return matches
