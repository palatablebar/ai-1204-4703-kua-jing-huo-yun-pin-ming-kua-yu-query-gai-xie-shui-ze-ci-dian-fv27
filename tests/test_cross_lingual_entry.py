"""跨语语义补漏经现有入口（HTTP /api/rewrite）回读候选与放行状态的端到端测试。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from freight_hs_query.cli import FreightHsRuntime
from freight_hs_query.server import dispatch_request


class TestCrossLingualRecallEntrypoint(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.runtime = FreightHsRuntime(Path(self._tmp.name) / "entry.sqlite3")
        self.runtime.seed_from_sample_data()

    def tearDown(self) -> None:
        self.runtime.close()
        self._tmp.cleanup()

    def test_zero_overlap_synonym_returns_candidate_via_rewrite_entry(self) -> None:
        """无语面命中英文近义表达经 /api/rewrite 仍须返回有效候选，并在追踪单中回读语义证据。"""
        status, body = dispatch_request(
            self.runtime,
            "POST",
            "/api/rewrite",
            {"query": "fastener for steel assembly", "declaration_id": "XLR-1"},
        )
        self.assertEqual(status, 200)

        lattice = body["expansion_lattice"]
        self.assertTrue(lattice["semantic_evidence"], "语义补漏必须产出证据")
        ev = lattice["semantic_evidence"][0]
        self.assertEqual(ev["query_term"], "fastener")
        self.assertEqual(ev["chapter_code"], "73")
        self.assertIn("7318.15", ev["hs_hints"])

        ranking = body["ranking"]
        self.assertTrue(ranking["candidates"], "即使无字面命中也必须产出有效候选")
        self.assertIn("min_edge_weight", ranking)

        gate = body["gate_decision"]
        self.assertIn("min_edge_weight", gate)
        self.assertIn("top_candidate_edge_weight", gate)
        self.assertIsNotNone(gate["top_candidate_hs_code"])

        # 经现有追踪入口回读完整证据链
        trace_id = body["trace_id"]
        st_trace, trace = dispatch_request(self.runtime, "GET", f"/api/traces/{trace_id}")
        self.assertEqual(st_trace, 200)
        evidence = trace["expansion_evidence"]
        self.assertTrue(evidence["semantic_recall_evidence"])
        self.assertIn("min_edge_weight", evidence)

    def test_repeat_query_cache_hit_preserves_edge_weights_and_gate(self) -> None:
        """重复查询命中缓存后，边权、语义证据与放行结论必须与首次计算完全一致（一次性切换）。"""
        payload = {"query": "rechargeable cell pack 3.7V", "declaration_id": "XLR-2"}
        _st, first = dispatch_request(self.runtime, "POST", "/api/rewrite", payload)
        _st2, second = dispatch_request(self.runtime, "POST", "/api/rewrite", payload)

        self.assertEqual(first["expansion_lattice"]["cache_status"], "MISS")
        self.assertEqual(second["expansion_lattice"]["cache_status"], "HIT")

        self.assertEqual(
            first["expansion_lattice"]["semantic_evidence"],
            second["expansion_lattice"]["semantic_evidence"],
        )
        self.assertEqual(
            first["expansion_lattice"]["min_edge_weight"],
            second["expansion_lattice"]["min_edge_weight"],
        )
        self.assertEqual(
            [c["hs_code"] for c in first["ranking"]["candidates"]],
            [c["hs_code"] for c in second["ranking"]["candidates"]],
        )
        self.assertEqual(
            first["gate_decision"]["decision"],
            second["gate_decision"]["decision"],
        )

    def test_ood_query_rejected_and_does_not_fabricate_semantic_candidate(self) -> None:
        """分布外未知品名不得被语义通道强行召回，门控保持显式拒识。"""
        status, body = dispatch_request(
            self.runtime,
            "POST",
            "/api/rewrite",
            {"query": "量子拓扑超导悬浮谐振腔 cryogenic metamaterial resonator", "declaration_id": "XLR-3"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(body["expansion_lattice"]["semantic_evidence"], [])
        self.assertEqual(body["gate_decision"]["decision"], "MANUAL_REVIEW")
        self.assertTrue(body["gate_decision"]["ood_flagged"])


if __name__ == "__main__":
    unittest.main()
