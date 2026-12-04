"""语义补漏召回、边权门控并簇与跨章隔离单元测试（TRAP-60 / TRAP-61 / TRAP-62）。"""

from __future__ import annotations

import unittest

from freight_hs_query.core.tariff_vault import TariffVault
from freight_hs_query.effective_epoch.service import EffectiveEpochService
from freight_hs_query.tariff_glossary.contracts import (
    SemanticRecallConfig,
    SynonymEdge,
)
from freight_hs_query.tariff_glossary.semantic_recall import (
    SemanticRecallEngine,
    has_literal_overlap,
    semantic_similarity,
)
from freight_hs_query.tariff_glossary.service import TariffGlossaryService


class TestSemanticRecall(unittest.TestCase):
    def setUp(self) -> None:
        self.vault = TariffVault(":memory:")
        self.epoch_service = EffectiveEpochService(self.vault)
        self.glossary = TariffGlossaryService(self.vault)
        self.epoch_service.register_epoch(
            "HS-2025-CN", "2025基线", "2025-01-01T00:00:00Z", "2026-01-01T00:00:00Z"
        )
        self.glossary.ingest_edges(
            "HS-2025-CN",
            [
                SynonymEdge("不锈钢螺钉", "stainless steel screw", "zh", "en", 0.95, "7318.15"),
                SynonymEdge("锂离子蓄电池", "li-ion battery", "zh", "en", 0.96, "8507.60"),
            ],
            replace_existing=True,
        )

    def tearDown(self) -> None:
        self.vault.close()

    def test_trap_60_zero_literal_overlap_synonym_is_recalled(self) -> None:
        """TRAP-60: 词表未收录且无字面重合的英文近义表达（fastener）必须经语义通道召回正确税则簇。"""
        # fastener 与词典术语无任何共享词元/子串
        self.assertFalse(has_literal_overlap("fastener", "stainless steel screw"))
        self.assertGreaterEqual(semantic_similarity("fastener", "stainless steel screw"), 0.50)

        matches = self.glossary.recall_semantic_matches(
            "HS-2025-CN",
            ("steel", "fastener", "m6"),
            literal_matched_terms=set(),
        )
        self.assertTrue(matches)
        top = matches[0]
        self.assertEqual(top.query_term, "fastener")
        self.assertEqual(top.hs_hints, ("7318.15",))
        self.assertEqual(top.chapter_code, "73")
        self.assertGreaterEqual(top.edge_weight, 0.60)

    def test_trap_60_semantic_channel_skips_terms_with_literal_hit(self) -> None:
        """TRAP-60: 已被词面通道命中的词元不得重复进入语义补漏通道（避免双重加分）。"""
        engine = SemanticRecallEngine(SemanticRecallConfig())
        snapshot = self.glossary.get_snapshot("HS-2025-CN")
        # “screw” 已字面命中，应被排除；仅 “fastener” 可补漏
        matches = engine.recall(
            query_terms=("screw", "fastener"),
            clusters=snapshot.clusters,
            literal_matched_terms={"screw"},
        )
        triggered = {m.query_term for m in matches}
        self.assertIn("fastener", triggered)
        self.assertNotIn("screw", triggered)

    def test_trap_60_ood_term_below_similarity_not_recalled(self) -> None:
        """TRAP-60: 与全部词典术语相似度低于阈值的分布外词元不得产出语义候选（噪声不进候选）。"""
        matches = self.glossary.recall_semantic_matches(
            "HS-2025-CN",
            ("quantum", "topological", "resonator"),
            literal_matched_terms=set(),
        )
        self.assertEqual(matches, [])

    def test_trap_61_low_edge_weight_cluster_excluded_from_recall(self) -> None:
        """TRAP-61: 簇最小边权低于召回门槛时，该簇不得借语义通道混入候选。"""
        self.glossary.ingest_edges(
            "HS-2025-CN",
            [SynonymEdge("弱连接装置", "weak linkage widget", "zh", "en", 0.62, "8414.59")],
            replace_existing=False,
        )
        # 提高召回边权门槛，弱边权簇应被过滤
        strict = SemanticRecallConfig(min_edge_weight=0.80)
        matches = self.glossary.recall_semantic_matches(
            "HS-2025-CN",
            ("widget",),
            literal_matched_terms=set(),
            config=strict,
        )
        self.assertTrue(all(m.edge_weight >= 0.80 for m in matches))

    def test_trap_62_cross_chapter_edges_rejected_and_kept_separate(self) -> None:
        """TRAP-62: 连接两个不同税则章的同义边必须被拒绝，不同章税目不可并为同一簇。"""
        edges = [
            SynonymEdge("不锈钢螺钉", "stainless steel screw", "zh", "en", 0.95, "7318.15"),
            SynonymEdge("锂离子蓄电池", "li-ion battery", "zh", "en", 0.96, "8507.60"),
            # 试图把第 73 章与第 85 章的术语强行并簇
            SynonymEdge("stainless steel screw", "li-ion battery", "en", "en", 0.93, "8507.60"),
        ]
        clusters, _digest, rejected = self.glossary.merge_edges_with_rejections(edges)
        conflict = rejected["CROSS_CHAPTER_CONFLICT"]
        self.assertTrue(conflict)
        for record in conflict:
            self.assertEqual(set(record["chapters"].split(",")), {"73", "85"})

        chapters = {c.chapter_code for c in clusters if c.chapter_code}
        self.assertIn("73", chapters)
        self.assertIn("85", chapters)
        # 核心约束：任何单一等价类都不得同时绑定两个不同税则章
        for cluster in clusters:
            self.assertLessEqual(len({cluster.chapter_code} - {""}), 1)
            terms = set(cluster.member_terms())
            self.assertFalse("stainless steel screw" in terms and "li-ion battery" in terms)
        # 两个税则章各自至少存在一个独立簇
        self.assertEqual(
            {c.chapter_code for c in clusters if c.chapter_code}, {"73", "85"}
        )

    def test_trap_61_low_weight_edges_do_not_join_clusters(self) -> None:
        """TRAP-61: 低于归并门槛的边不参与并簇，边权决定成员资格。"""
        edges = [
            SynonymEdge("不锈钢螺钉", "stainless steel screw", "zh", "en", 0.95, "7318.15"),
            SynonymEdge("stainless steel screw", "dubious alias", "en", "en", 0.55, "7318.15"),
        ]
        clusters, _digest, rejected = self.glossary.merge_edges_with_rejections(edges)
        self.assertTrue(rejected["LOW_EDGE_WEIGHT"])
        all_terms = {t for c in clusters for t in c.member_terms()}
        self.assertNotIn("dubious alias", all_terms)

    def test_cluster_carries_min_edge_weight_and_chapter(self) -> None:
        snapshot = self.glossary.get_snapshot("HS-2025-CN")
        screw_cluster = next(
            c for c in snapshot.clusters if "stainless steel screw" in c.member_terms()
        )
        self.assertEqual(screw_cluster.chapter_code, "73")
        self.assertGreater(screw_cluster.min_edge_weight, 0.0)
        self.assertTrue(all(m.edge_weight > 0.0 for m in screw_cluster.members))


if __name__ == "__main__":
    unittest.main()
