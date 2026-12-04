"""边权向排位与歧义门控传播、语义补漏全链路集成测试（TRAP-63 / TRAP-64 / TRAP-65）。"""

from __future__ import annotations

import unittest

from freight_hs_query.ambiguity_gate.service import AmbiguityGateService
from freight_hs_query.bilingual_expand.service import BilingualExpandService
from freight_hs_query.core.tariff_vault import TariffVault
from freight_hs_query.effective_epoch.service import EffectiveEpochService
from freight_hs_query.heading_ranker.contracts import HeadingCandidate, RankingConfig, RankingResult
from freight_hs_query.heading_ranker.hybrid_scorer import HybridHeadingScorer
from freight_hs_query.heading_ranker.service import HeadingRankerService
from freight_hs_query.tariff_glossary.contracts import SynonymEdge
from freight_hs_query.tariff_glossary.service import TariffGlossaryService
from freight_hs_query.token_offsets.service import TokenOffsetService


class TestEdgeWeightPropagation(unittest.TestCase):
    def setUp(self) -> None:
        self.vault = TariffVault(":memory:")
        self.token_service = TokenOffsetService()
        self.glossary = TariffGlossaryService(self.vault)
        self.epoch_service = EffectiveEpochService(self.vault)
        self.expand = BilingualExpandService(
            self.vault, self.token_service, self.glossary, self.epoch_service
        )
        self.ranker = HeadingRankerService(self.vault)
        self.gate = AmbiguityGateService()

        reg = self.epoch_service.register_epoch(
            "HS-2025-CN", "2025基线", "2025-01-01T00:00:00Z", "2026-01-01T00:00:00Z"
        )
        # 高边权簇 -> 8507.60；相对低边权簇（0.82，仍高于归并门槛 0.80）-> 8504.40
        self.glossary.ingest_edges(
            "HS-2025-CN",
            [
                SynonymEdge("锂离子蓄电池", "li-ion battery", "zh", "en", 0.96, "8507.60"),
                SynonymEdge("弱证据变流器", "weak converter unit", "zh", "en", 0.82, "8504.40"),
                SynonymEdge("不锈钢螺钉", "stainless steel screw", "zh", "en", 0.95, "7318.15"),
            ],
            replace_existing=True,
        )
        self.vault.upsert_headings(
            "HS-2025-CN",
            [
                {
                    "hs_code": "8507.60",
                    "title_zh": "锂离子蓄电池",
                    "title_en": "Lithium-ion electric accumulators",
                    "duty_rate": 0.08,
                    "keywords": ["锂离子蓄电池", "li-ion", "battery"],
                    "vector": [0.98, 0.02, 0.05],
                },
                {
                    "hs_code": "8504.40",
                    "title_zh": "静止式变流器",
                    "title_en": "Static power converters",
                    "duty_rate": 0.05,
                    "keywords": ["弱证据变流器", "converter", "unit"],
                    "vector": [0.25, 0.02, 0.96],
                },
                {
                    "hs_code": "7318.15",
                    "title_zh": "不锈钢螺钉",
                    "title_en": "Stainless steel screws",
                    "duty_rate": 0.06,
                    "keywords": ["不锈钢螺钉", "screw"],
                    "vector": [0.02, 0.99, 0.03],
                },
            ],
        )
        self.epoch_service.activate_epoch("HS-2025-CN", expected_version=reg.epoch.lock_version)

    def tearDown(self) -> None:
        self.vault.close()

    def test_trap_63_edge_weight_propagates_to_lattice_and_ranking(self) -> None:
        """TRAP-63: 同义边权必须随扩展节点传播，并在排位结果中体现为最低边权与候选支撑边权。"""
        _tokens, lattice = self.expand.expand_query("weak converter unit")
        # 词图最低边权由 0.82 的弱证据簇决定
        self.assertAlmostEqual(lattice.min_edge_weight, 0.82, places=6)

        # 弱证据簇节点必须携带簇边权下限（0.82）
        weak_nodes = [n for n in lattice.nodes if n.synset_id and "weak" in n.term]
        self.assertTrue(weak_nodes)
        weak_cluster = next(
            c for c in self.glossary.get_snapshot("HS-2025-CN").clusters
            if "weak converter unit" in c.member_terms()
        )
        self.assertAlmostEqual(weak_cluster.min_edge_weight, 0.82, places=6)
        self.assertTrue(all(abs(n.edge_weight - 0.82) <= 1e-9 for n in weak_nodes))

        ranking = self.ranker.rank_for_lattice(lattice)
        # 排位结果携带全局最低边权，供歧义门控使用
        self.assertAlmostEqual(ranking.min_edge_weight, 0.82, places=6)

    def test_trap_63_semantic_only_candidate_carries_weak_support_edge(self) -> None:
        """TRAP-63: 仅由语义补漏支撑的候选，其支撑边权必须反映簇边权而非字面 1.0。"""
        # “fastener” 无字面命中（heading 关键词不含 fastener），只能经 0.95 的螺钉簇语义补漏到达
        _tokens, lattice = self.expand.expand_query("fastener")
        self.assertTrue(lattice.semantic_evidence)
        ranking = self.ranker.rank_for_lattice(lattice)
        screw = next(c for c in ranking.candidates if c.hs_code == "7318.15")
        self.assertTrue(screw.semantic_only)
        # 支撑边权来自语义补漏簇（0.95），不得伪造为字面 1.0
        self.assertLess(screw.support_edge_weight, 1.0)
        self.assertLessEqual(screw.support_edge_weight, 0.95 + 1e-9)

    def test_trap_63_lower_edge_weight_candidate_cannot_overtake(self) -> None:
        """TRAP-63: 原始词法/语义信号对称时，低边权候选经折损后不得反超高边权候选。"""
        scorer = HybridHeadingScorer(RankingConfig(edge_weight_max_penalty=0.25))
        # 两个税目各含一个独占关键词，词长/向量完全对称，原始 BM25 与语义分一致
        rows = [
            {
                "hs_code": "8507.60",
                "title_zh": "甲",
                "title_en": "Alpha item",
                "duty_rate": 0.08,
                "keywords_json": '["alphaword"]',
                "vector_json": "[0.5, 0.5, 0.5]",
            },
            {
                "hs_code": "8504.40",
                "title_zh": "乙",
                "title_en": "Beta item",
                "duty_rate": 0.05,
                "keywords_json": '["betaword"]',
                "vector_json": "[0.5, 0.5, 0.5]",
            },
        ]
        result = scorer.score_headings(
            epoch_id="HS-2025-CN",
            heading_rows=rows,
            weighted_query_terms={"alphaword": 1.0, "betaword": 1.0},
            hs_hint_weights={},
            original_terms=("alphaword", "betaword"),
            # 甲由高边权证据支撑，乙由低边权证据支撑
            term_edge_weights={"alphaword": 0.96, "betaword": 0.66},
            semantic_only_terms=frozenset(),
        )
        by_code = {c.hs_code: c for c in result.candidates}
        # 原始信号对称，唯一差异是边权折损 -> 高边权甲必须排在低边权乙之前
        self.assertEqual(result.candidates[0].hs_code, "8507.60")
        self.assertGreater(by_code["8507.60"].fused_score, by_code["8504.40"].fused_score)
        self.assertAlmostEqual(by_code["8507.60"].support_edge_weight, 0.96, places=6)
        self.assertAlmostEqual(by_code["8504.40"].support_edge_weight, 0.66, places=6)

    def test_trap_64_low_edge_weight_blocks_auto_pass_even_when_confident(self) -> None:
        """TRAP-64: 即便概率分布看起来高置信，最低边权不足时门控也必须转人工复核。"""
        logits = (6.2, 1.0, 0.4)
        candidates = tuple(
            HeadingCandidate(
                rank=i + 1,
                hs_code=f"850{i}.00",
                title_zh=f"税目{i}",
                title_en=f"H{i}",
                duty_rate=0.05,
                bm25_score=4.0,
                semantic_cosine=0.9,
                lexical_rank=float(i + 1),
                semantic_rank=float(i + 1),
                lexical_quantile=1.0 - i * 0.3,
                semantic_quantile=1.0 - i * 0.3,
                fused_score=v / 6.0,
                fused_logit=v,
                raw_probability=0.0,
                support_edge_weight=0.62 if i == 0 else 0.60,
            )
            for i, v in enumerate(logits)
        )
        ranking = RankingResult(
            epoch_id="HS-2025-CN",
            total_headings_evaluated=3,
            lexical_coverage=0.8,
            max_bm25_score=4.0,
            max_semantic_cosine=0.9,
            logsumexp_value=max(logits),
            candidates=candidates,
            all_logits=logits,
            min_edge_weight=0.60,
        )
        decision = self.gate.evaluate_ranking(ranking, temperature=1.0)
        self.assertEqual(decision.decision, "MANUAL_REVIEW")
        self.assertTrue(
            "LOW_EDGE_WEIGHT_EVIDENCE" in decision.rejection_reasons
            or "LOW_TOP_CANDIDATE_EDGE_WEIGHT" in decision.rejection_reasons
        )
        self.assertIsNone(decision.recommended_hs_code)

    def test_trap_64_high_edge_weight_clear_winner_still_auto_passes(self) -> None:
        """TRAP-64 反向对照：边权充足且置信度高时，门控维持自动放行，不因新门限误杀。"""
        logits = (6.2, 1.0, 0.4)
        candidates = tuple(
            HeadingCandidate(
                rank=i + 1,
                hs_code=f"850{i}.00",
                title_zh=f"税目{i}",
                title_en=f"H{i}",
                duty_rate=0.05,
                bm25_score=4.0,
                semantic_cosine=0.9,
                lexical_rank=float(i + 1),
                semantic_rank=float(i + 1),
                lexical_quantile=1.0 - i * 0.3,
                semantic_quantile=1.0 - i * 0.3,
                fused_score=v / 6.0,
                fused_logit=v,
                raw_probability=0.0,
                support_edge_weight=0.96,
            )
            for i, v in enumerate(logits)
        )
        ranking = RankingResult(
            epoch_id="HS-2025-CN",
            total_headings_evaluated=3,
            lexical_coverage=0.8,
            max_bm25_score=4.0,
            max_semantic_cosine=0.9,
            logsumexp_value=max(logits),
            candidates=candidates,
            all_logits=logits,
            min_edge_weight=0.96,
        )
        decision = self.gate.evaluate_ranking(ranking, temperature=1.0)
        self.assertEqual(decision.decision, "AUTO_PASS")
        self.assertEqual(decision.recommended_hs_code, "8500.00")

    def test_trap_65_semantic_only_recall_produces_candidate_but_forces_review(self) -> None:
        """TRAP-65: 无语面命中的语义补漏可产出有效候选，但仅靠该通道支撑时强制人工复核。"""
        # “fastener” 不在词表、heading 关键词也不含该词，且与 stainless steel screw 无字面重合
        _tokens, lattice = self.expand.expand_query("fastener")
        self.assertTrue(lattice.semantic_evidence)
        self.assertEqual(lattice.semantic_evidence[0].query_term, "fastener")
        self.assertEqual(lattice.semantic_evidence[0].chapter_code, "73")

        ranking = self.ranker.rank_for_lattice(lattice)
        self.assertTrue(ranking.candidates)
        self.assertTrue(ranking.has_semantic_only_candidate)
        decision = self.gate.evaluate_ranking(ranking)
        # 候选有效（存在 Top 候选），但语义补漏不直接放行
        self.assertIsNotNone(decision.top_candidate_hs_code)
        self.assertTrue(
            decision.decision == "MANUAL_REVIEW"
            and "SEMANTIC_ONLY_RECALL_REVIEW" in decision.rejection_reasons
        )


if __name__ == "__main__":
    unittest.main()
