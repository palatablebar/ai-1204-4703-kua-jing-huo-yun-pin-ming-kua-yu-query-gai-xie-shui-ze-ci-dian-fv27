"""顺序无关的并查集多语同义等价类归并引擎（TRAP-22 / TRAP-61 / TRAP-62）。"""

from __future__ import annotations

import hashlib
import re
import unicodedata

from freight_hs_query.tariff_glossary.contracts import (
    SynonymEdge,
    SynsetCluster,
    SynsetMember,
)

LANG_PRIORITY = {"zh": 0, "en": 1, "abbrev": 2}
SPACE_RE = re.compile(r"\s+")
# 等价类归并的默认可信度门槛：低于该边权的同义边不参与并簇（边权决定成员）
DEFAULT_MIN_EDGE_WEIGHT = 0.80


def normalize_glossary_term(term: str) -> str:
    """对词典术语执行 NFKC、去冗余空白与大小写折叠，保证多语键一致。"""
    folded = unicodedata.normalize("NFKC", str(term)).strip()
    folded = SPACE_RE.sub(" ", folded)
    return folded.casefold()


def hs_chapter_of(hs_hint: str) -> str:
    """提取 HS 编码前 2 位作为税则章号；非编码提示返回空串（不参与跨章约束）。"""
    digits = re.sub(r"\D", "", str(hs_hint or ""))
    return digits[:2] if len(digits) >= 2 else ""


def _lang_rank(lang: str) -> int:
    return LANG_PRIORITY.get(lang.lower().strip(), 9)


class _DisjointSet:
    """路径压缩 + 确定性字典序按根合并的并查集。"""

    def __init__(self) -> None:
        self._parent: dict[str, str] = {}

    def add(self, item: str) -> None:
        if item not in self._parent:
            self._parent[item] = item

    def find(self, item: str) -> str:
        root = item
        while self._parent[root] != root:
            root = self._parent[root]
        curr = item
        while self._parent[curr] != root:
            nxt = self._parent[curr]
            self._parent[curr] = root
            curr = nxt
        return root

    def union(self, left: str, right: str) -> None:
        self.add(left)
        self.add(right)
        r_left = self.find(left)
        r_right = self.find(right)
        if r_left == r_right:
            return
        if r_left < r_right:
            self._parent[r_right] = r_left
        else:
            self._parent[r_left] = r_right

    def components(self) -> dict[str, list[str]]:
        groups: dict[str, list[str]] = {}
        for item in sorted(self._parent):
            root = self.find(item)
            groups.setdefault(root, []).append(item)
        return groups


class SynsetMerger:
    """将任意顺序输入的多语同义边归并为确定性等价类集合，代表元与 ID 严格顺序无关。"""

    def merge(self, edges: list[SynonymEdge]) -> tuple[tuple[SynsetCluster, ...], str]:
        """向后兼容入口：沿用历史归并语义（不做边权/跨章拦截），成员边权全部按 1.0 记录。"""
        clusters, digest, _ = self.merge_guarded(
            edges,
            min_edge_weight=0.0,
            enforce_chapter_partition=False,
        )
        return clusters, digest

    def merge_guarded(
        self,
        edges: list[SynonymEdge],
        min_edge_weight: float = DEFAULT_MIN_EDGE_WEIGHT,
        enforce_chapter_partition: bool = True,
    ) -> tuple[tuple[SynsetCluster, ...], str, dict[str, list[dict[str, str]]]]:
        """边权门控 + 税则章隔离的归并（严格顺序无关）。

        - 边权决定成员：``weight < min_edge_weight`` 的同义边不参与并簇（TRAP-61）。
        - 不同章税目不可并成一簇：连接两个不同章号词元的边被拒绝（TRAP-62）。
        - 章号先由每个词元的全部入边提示独立确定（与边到达顺序无关），再做并查集，
          从而保证任意打乱/翻转边顺序后等价类、代表元、synset_id 与摘要完全一致。
        - 返回值第三项为按原因码分组的被拒边审计清单，供追踪与回归测试核对。
        """
        # 阶段 0：规范化并按规范键排序，获得与输入顺序无关的确定性处理序列
        norm_edges: list[tuple[str, str, float, str, str, str, str, str]] = []
        for edge in edges:
            norm_a = normalize_glossary_term(edge.term_a)
            norm_b = normalize_glossary_term(edge.term_b)
            if not norm_a or not norm_b:
                continue
            norm_edges.append(
                (
                    norm_a,
                    norm_b,
                    float(edge.weight),
                    edge.hs_hint.strip(),
                    edge.term_a.strip(),
                    edge.term_b.strip(),
                    edge.lang_a.strip().lower() or "en",
                    edge.lang_b.strip().lower() or "en",
                )
            )
        norm_edges.sort(key=lambda e: (e[0], e[1], e[2], e[3]))

        rejected: dict[str, list[dict[str, str]]] = {
            "LOW_EDGE_WEIGHT": [],
            "CROSS_CHAPTER_CONFLICT": [],
        }
        eligible: list[tuple[str, str, float, str, str, str, str, str]] = []
        observed_surfaces: dict[str, set[str]] = {}
        observed_langs: dict[str, set[str]] = {}
        term_hs_hints: dict[str, set[str]] = {}
        term_best_edge: dict[str, float] = {}
        # 每个词元由其全部入边提示推导出的章号集合（顺序无关）
        node_chapters: dict[str, set[str]] = {}

        def _register(norm: str, raw: str, lang: str, hint: str, weight: float) -> None:
            observed_surfaces.setdefault(norm, set()).add(raw)
            observed_langs.setdefault(norm, set()).add(lang or "en")
            term_best_edge[norm] = max(term_best_edge.get(norm, weight), weight)
            if hint:
                term_hs_hints.setdefault(norm, set()).add(hint)
                chapter = hs_chapter_of(hint)
                if chapter:
                    node_chapters.setdefault(norm, set()).add(chapter)

        # 阶段 1：边权门控（TRAP-61），并累积每个词元独立的章号/边权/表面信息
        for norm_a, norm_b, weight, hint, raw_a, raw_b, lang_a, lang_b in norm_edges:
            if weight < float(min_edge_weight):
                rejected["LOW_EDGE_WEIGHT"].append(
                    {
                        "term_a": raw_a,
                        "term_b": raw_b,
                        "weight": str(weight),
                        "threshold": str(float(min_edge_weight)),
                    }
                )
                continue
            eligible.append((norm_a, norm_b, weight, hint, raw_a, raw_b, lang_a, lang_b))
            _register(norm_a, raw_a, lang_a, hint, weight)
            _register(norm_b, raw_b, lang_b, hint, weight)

        # 阶段 2：跨章隔离（TRAP-62）。章号已由词元全量入边确定，与处理顺序无关。
        dsu = _DisjointSet()
        for norm in set(node_chapters) | {n for e in eligible for n in (e[0], e[1])}:
            dsu.add(norm)

        accepted: list[tuple[str, str, float, str, str, str, str, str]] = []
        for norm_a, norm_b, weight, hint, raw_a, raw_b, lang_a, lang_b in eligible:
            edge_chapter = hs_chapter_of(hint)
            if enforce_chapter_partition and edge_chapter:
                bound = set(node_chapters.get(norm_a, set())) | set(node_chapters.get(norm_b, set()))
                bound.add(edge_chapter)
                if len(bound) > 1:
                    rejected["CROSS_CHAPTER_CONFLICT"].append(
                        {
                            "term_a": raw_a,
                            "term_b": raw_b,
                            "weight": str(weight),
                            "chapters": ",".join(sorted(bound)),
                            "hs_hint": hint,
                        }
                    )
                    continue
            accepted.append((norm_a, norm_b, weight, hint, raw_a, raw_b, lang_a, lang_b))
            dsu.union(norm_a, norm_b)

        clusters: list[SynsetCluster] = []
        for members_norm in dsu.components().values():
            sorted_norms = sorted(set(members_norm))
            member_objs: list[SynsetMember] = []
            hs_union: set[str] = set()
            edge_weights: list[float] = []
            for norm in sorted_norms:
                best_lang = min(observed_langs.get(norm, {"en"}), key=lambda lg: (_lang_rank(lg), lg))
                best_surface = min(observed_surfaces.get(norm, {norm}))
                member_weight = float(term_best_edge.get(norm, 1.0))
                member_objs.append(
                    SynsetMember(
                        normalized_term=norm,
                        surface_term=best_surface,
                        lang=best_lang,
                        edge_weight=member_weight,
                    )
                )
                edge_weights.append(member_weight)
                hs_union.update(term_hs_hints.get(norm, set()))

            canonical_member = min(
                member_objs,
                key=lambda m: (_lang_rank(m.lang), len(m.normalized_term), m.normalized_term),
            )
            synset_fingerprint = "|".join(sorted_norms)
            synset_id = "SYN-" + hashlib.sha256(synset_fingerprint.encode("utf-8")).hexdigest()[:10]
            chapter_set = {hs_chapter_of(h) for h in hs_union}
            chapter_set.discard("")
            clusters.append(
                SynsetCluster(
                    synset_id=synset_id,
                    canonical_term=canonical_member.normalized_term,
                    members=tuple(sorted(member_objs, key=lambda m: (_lang_rank(m.lang), m.normalized_term))),
                    hs_hints=tuple(sorted(hs_union)),
                    min_edge_weight=min(edge_weights) if edge_weights else 1.0,
                    chapter_code=min(chapter_set) if chapter_set else "",
                )
            )

        clusters.sort(key=lambda c: (c.canonical_term, c.synset_id))
        digest_payload = "\n".join(
            "|".join(
                (
                    c.synset_id,
                    c.canonical_term,
                    ",".join(c.member_terms()),
                    ",".join(c.hs_hints),
                    f"{c.min_edge_weight:.6f}",
                    c.chapter_code,
                )
            )
            for c in clusters
        )
        glossary_digest = hashlib.sha256(digest_payload.encode("utf-8")).hexdigest()[:16]
        return tuple(clusters), glossary_digest, rejected
