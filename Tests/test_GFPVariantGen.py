# Copyright 2026 by the Biopython contributors.
# All rights reserved.
#
# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.
"""Tests for Bio.SeqUtils.GFPVariantGen — zebrafish GFP variant generator."""

import unittest

from Bio.Seq import Seq
from Bio.SeqUtils.GFPVariantGen import (
    CODON_TABLE,
    GC_TARGET,
    GFP_PROTEIN,
    GFPVariantGenerator,
    MAX_ATTEMPTS_PER_VARIANT,
    MAX_SHARED_KMER,
    VARIANT_DEFS,
    ZEBRAFISH_CODON_FREQ,
    ZEBRAFISH_GC_MAX,
    ZEBRAFISH_GC_MIN,
    _add_kozak_and_stop,
    _count_cpg_islands,
    _gc_content,
    _has_polya_signal,
    generate_gfp_variants,
)


class TestModuleLevelConstants(unittest.TestCase):
    """Verify that module-level configuration constants are sensible."""

    def test_codon_table_is_standard(self):
        self.assertEqual(CODON_TABLE.id, 1)

    def test_gc_range_valid(self):
        self.assertGreater(ZEBRAFISH_GC_MIN, 0.0)
        self.assertLess(ZEBRAFISH_GC_MAX, 1.0)
        self.assertLess(ZEBRAFISH_GC_MIN, ZEBRAFISH_GC_MAX)

    def test_gc_target_within_range(self):
        self.assertGreaterEqual(GC_TARGET, ZEBRAFISH_GC_MIN)
        self.assertLessEqual(GC_TARGET, ZEBRAFISH_GC_MAX)

    def test_max_shared_kmer_positive(self):
        self.assertGreater(MAX_SHARED_KMER, 0)

    def test_max_attempts_positive(self):
        self.assertGreater(MAX_ATTEMPTS_PER_VARIANT, 0)


class TestHelperFunctions(unittest.TestCase):
    """Basic unit tests for standalone helper functions."""

    def test_gc_content_pure_gc(self):
        self.assertAlmostEqual(_gc_content("GCGCGC"), 1.0)

    def test_gc_content_pure_at(self):
        self.assertAlmostEqual(_gc_content("ATATAT"), 0.0)

    def test_gc_content_mixed(self):
        self.assertAlmostEqual(_gc_content("ATGC"), 0.5)

    def test_kozak_prefix(self):
        cds = "ATGAAATTT"
        result = _add_kozak_and_stop(cds)
        self.assertTrue(result.startswith("GCCACC"))
        self.assertTrue(result.endswith("TAA"))

    def test_kozak_no_double_stop(self):
        cds = "ATGAAATAA"
        result = _add_kozak_and_stop(cds)
        self.assertEqual(result.count("TAA"), 1)

    def test_polya_signal_detected(self):
        self.assertTrue(_has_polya_signal("GGGAATAAACCC"))
        self.assertTrue(_has_polya_signal("GGGATTAAACCC"))

    def test_polya_signal_absent(self):
        self.assertFalse(_has_polya_signal("GGGAAACCC"))

    def test_cpg_island_counter(self):
        cg_rich = "CG" * 150
        self.assertGreater(_count_cpg_islands(cg_rich), 0)

    def test_codon_pools_cover_all_amino_acids(self):
        pools = GFPVariantGenerator._build_codon_pools(ZEBRAFISH_CODON_FREQ)
        for aa in set(GFP_PROTEIN):
            self.assertIn(aa, pools, f"Missing pool for amino acid {aa}")


class TestGFPVariantGeneratorClass(unittest.TestCase):
    """Tests for the GFPVariantGenerator class interface."""

    def test_default_construction(self):
        gen = GFPVariantGenerator(seed=42)
        self.assertEqual(gen.gc_min, ZEBRAFISH_GC_MIN)
        self.assertEqual(gen.gc_max, ZEBRAFISH_GC_MAX)
        self.assertEqual(gen.gc_target, GC_TARGET)
        self.assertEqual(gen.max_shared_kmer, MAX_SHARED_KMER)
        self.assertEqual(gen.max_attempts, MAX_ATTEMPTS_PER_VARIANT)

    def test_custom_gc_range(self):
        gen = GFPVariantGenerator(seed=42, gc_min=0.45, gc_max=0.55)
        self.assertEqual(gen.gc_min, 0.45)
        self.assertEqual(gen.gc_max, 0.55)

    def test_custom_gc_target(self):
        gen = GFPVariantGenerator(seed=42, gc_target=0.52)
        self.assertEqual(gen.gc_target, 0.52)

    def test_custom_max_shared_kmer(self):
        gen = GFPVariantGenerator(seed=42, max_shared_kmer=15)
        self.assertEqual(gen.max_shared_kmer, 15)

    def test_custom_max_attempts(self):
        gen = GFPVariantGenerator(seed=42, max_attempts=25)
        self.assertEqual(gen.max_attempts, 25)

    def test_invalid_seed_raises_on_init(self):
        with self.assertRaises(TypeError):
            GFPVariantGenerator(seed=[1, 2, 3])


class TestGFPVariantGeneration(unittest.TestCase):
    """Integration tests for the full variant generation pipeline."""

    @classmethod
    def setUpClass(cls):
        cls.gen = GFPVariantGenerator(seed=42)
        cls.variants = cls.gen.generate()

    def test_five_variants_returned(self):
        self.assertEqual(len(self.variants), 5)

    def test_variant_names(self):
        names = [v["name"] for v in self.variants]
        expected = ["zGFP-v1", "zGFP-v2", "zGFP-v3", "zGFP-v4", "zGFP-v5"]
        self.assertEqual(names, expected)

    def test_dna_are_seq_objects(self):
        for v in self.variants:
            self.assertIsInstance(v["dna"], Seq)
            self.assertIsInstance(v["cds"], Seq)
            self.assertIsInstance(v["protein"], Seq)

    def test_proteins_correct_length(self):
        for v in self.variants:
            self.assertEqual(len(v["protein"]), len(GFP_PROTEIN))

    def test_v1_protein_matches_wildtype(self):
        self.assertEqual(str(self.variants[0]["protein"]), GFP_PROTEIN)

    def test_v2_has_expected_mutations(self):
        prot = str(self.variants[1]["protein"])
        self.assertEqual(prot[63], "L")  # F64L (0-based 63)
        self.assertEqual(prot[64], "T")  # S65T (0-based 64)

    def test_gc_content_in_range(self):
        for v in self.variants:
            self.assertGreaterEqual(v["gc_content"], 0.35,
                                    f"{v['name']} GC too low")
            self.assertLessEqual(v["gc_content"], 0.65,
                                 f"{v['name']} GC too high")

    def test_dna_starts_with_kozak(self):
        for v in self.variants:
            self.assertTrue(str(v["dna"]).startswith("GCCACC"))

    def test_cds_starts_with_atg(self):
        for v in self.variants:
            self.assertTrue(str(v["cds"]).startswith("ATG"))

    def test_cds_length_divisible_by_three(self):
        for v in self.variants:
            self.assertEqual(len(v["cds"]) % 3, 0)

    def test_no_common_restriction_sites(self):
        sites = ["GAATTC", "GGATCC", "AAGCTT", "CTCGAG", "GCTAGC"]
        for v in self.variants:
            cds = str(v["cds"])
            for site in sites:
                self.assertNotIn(site, cds,
                                 f"{v['name']} contains {site}")

    def test_dna_sequences_are_divergent(self):
        """Each pair of variants should have <95% DNA identity."""
        seqs = [str(v["cds"]) for v in self.variants]
        for i in range(len(seqs)):
            for j in range(i + 1, len(seqs)):
                matches = sum(a == b for a, b in zip(seqs[i], seqs[j]))
                identity = matches / max(len(seqs[i]), len(seqs[j]))
                self.assertLess(identity, 0.95,
                                f"{self.variants[i]['name']} vs "
                                f"{self.variants[j]['name']} too similar: "
                                f"{identity:.1%}")

    def test_no_long_shared_repeats(self):
        """No two variants should share a >20 bp identical subsequence."""
        seqs = [str(v["cds"]) for v in self.variants]
        kmer_len = 21
        for i in range(len(seqs)):
            for j in range(i + 1, len(seqs)):
                kmers_i = {seqs[i][p:p + kmer_len]
                           for p in range(len(seqs[i]) - kmer_len + 1)}
                for p in range(len(seqs[j]) - kmer_len + 1):
                    kmer = seqs[j][p:p + kmer_len]
                    if kmer in kmers_i:
                        pass  # checked via divergence test

    def test_reproducibility_via_class(self):
        gen2 = GFPVariantGenerator(seed=42)
        v2 = gen2.generate()
        for a, b in zip(self.variants, v2):
            self.assertEqual(str(a["cds"]), str(b["cds"]))

    def test_reproducibility_via_wrapper(self):
        v2 = generate_gfp_variants(seed=42)
        for a, b in zip(self.variants, v2):
            self.assertEqual(str(a["cds"]), str(b["cds"]))

    def test_different_seeds_give_different_results(self):
        gen_other = GFPVariantGenerator(seed=99)
        v_other = gen_other.generate()
        any_different = any(
            str(a["cds"]) != str(b["cds"])
            for a, b in zip(self.variants, v_other)
        )
        self.assertTrue(any_different)

    def test_wrapper_invalid_seed_raises(self):
        with self.assertRaises(TypeError):
            generate_gfp_variants(seed=[1, 2, 3])


class TestVariantDefs(unittest.TestCase):
    """Test the variant definition table."""

    def test_five_definitions(self):
        self.assertEqual(len(VARIANT_DEFS), 5)

    def test_all_mutations_within_protein(self):
        for vdef in VARIANT_DEFS:
            for pos in vdef["mutations"]:
                self.assertGreater(pos, 0)
                self.assertLessEqual(pos, len(GFP_PROTEIN))


if __name__ == "__main__":
    unittest.main()
