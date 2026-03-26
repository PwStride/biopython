# Copyright 2026 by the Biopython contributors. All rights reserved.
#
# This file is part of the Biopython distribution and governed by your
# choice of the "Biopython License Agreement" or the "BSD 3-Clause License".
# Please see the LICENSE file that should have been included as part of this
# package.

"""Tests for Bio.PDB.MutationImpact module."""

import os
import unittest

from Bio.PDB.MutationImpact import (
    DEFAULT_CLASH_TOLERANCE,
    MutationImpactPredictor,
    MutationImpactResult,
    SIDECHAIN_HEAVY_ATOM_COUNT,
    SIDECHAIN_MAX_RADIUS,
    STANDARD_AA_CODES,
    VDW_RADII,
    _get_vdw_radius,
    _validate_aa,
)
from Bio.PDB.PDBExceptions import PDBException


PDB_FILE = os.path.join("Tests", "PDB", "2BEG.pdb")
if not os.path.exists(PDB_FILE):
    PDB_FILE = os.path.join(os.path.dirname(__file__), "PDB", "2BEG.pdb")


class TestMutationImpactPredictor(unittest.TestCase):
    """Tests for the MutationImpactPredictor class."""

    @classmethod
    def setUpClass(cls):
        cls.predictor = MutationImpactPredictor(PDB_FILE)

    def test_same_residue_mutation(self):
        """Mutating to the same amino acid should always be tolerated."""
        result = self.predictor.predict(chain_id="A", residue_id=17, new_aa="LEU")
        self.assertFalse(result.is_destabilizing)
        self.assertFalse(result.has_clashes)
        self.assertEqual(result.original_aa, "LEU")
        self.assertEqual(result.new_aa, "LEU")
        self.assertEqual(len(result.clashes), 0)
        self.assertAlmostEqual(result.sidechain_radius_change, 0.0)
        self.assertEqual(result.heavy_atom_count_change, 0)

    def test_small_to_large_mutation_flags_clashes(self):
        """Mutating a small residue to TRP in a packed region should flag clashes."""
        # ALA->TRP is a large increase in side-chain volume
        # Residue 30 is ALA in chain A of 2BEG
        result = self.predictor.predict(chain_id="A", residue_id=30, new_aa="TRP")
        self.assertEqual(result.original_aa, "ALA")
        self.assertEqual(result.new_aa, "TRP")
        self.assertGreater(result.sidechain_radius_change, 0.0)
        # TRP has 10 heavy atoms vs ALA's 1 → +9
        self.assertGreater(result.heavy_atom_count_change, 0)
        # In a beta-sheet fibril, ALA->TRP should create clashes
        self.assertTrue(result.has_clashes)
        self.assertTrue(result.is_destabilizing)

    def test_large_to_small_mutation_tolerated(self):
        """Mutating a large residue to a smaller one should generally be tolerated."""
        # PHE->ALA reduces volume drastically
        result = self.predictor.predict(chain_id="A", residue_id=19, new_aa="ALA")
        self.assertEqual(result.original_aa, "PHE")
        self.assertEqual(result.new_aa, "ALA")
        self.assertLess(result.sidechain_radius_change, 0.0)
        # PHE has 7 heavy atoms vs ALA's 1 → -6
        self.assertLess(result.heavy_atom_count_change, 0)
        self.assertFalse(result.has_clashes)

    def test_invalid_chain_raises(self):
        """Requesting a nonexistent chain should raise PDBException."""
        with self.assertRaises(PDBException):
            self.predictor.predict(chain_id="Z", residue_id=17, new_aa="ALA")

    def test_invalid_residue_raises(self):
        """Requesting a nonexistent residue should raise PDBException."""
        with self.assertRaises(PDBException):
            self.predictor.predict(chain_id="A", residue_id=9999, new_aa="ALA")

    def test_invalid_new_aa_raises(self):
        """Requesting a non-standard amino acid should raise PDBException."""
        with self.assertRaises(PDBException) as ctx:
            self.predictor.predict(chain_id="A", residue_id=17, new_aa="XYZ")
        self.assertIn("XYZ", str(ctx.exception))
        self.assertIn("standard amino acid", str(ctx.exception))

    def test_result_summary(self):
        """The summary method should return a non-empty string."""
        result = self.predictor.predict(chain_id="A", residue_id=17, new_aa="ALA")
        summary = result.summary()
        self.assertIn("Mutation:", summary)
        self.assertIn("Prediction:", summary)
        self.assertIn("Steric clashes:", summary)
        self.assertIn("Heavy-atom count change:", summary)

    def test_result_repr(self):
        """The repr should include mutation details and status."""
        result = self.predictor.predict(chain_id="A", residue_id=17, new_aa="ALA")
        text = repr(result)
        self.assertIn("MutationImpactResult", text)
        self.assertIn("A:", text)

    def test_neighbor_count_positive(self):
        """Non-self mutations should find at least some neighbors."""
        result = self.predictor.predict(chain_id="A", residue_id=20, new_aa="TRP")
        self.assertGreater(result.neighbor_count, 0)

    def test_clash_details(self):
        """Clash entries should have required keys."""
        result = self.predictor.predict(chain_id="A", residue_id=30, new_aa="TRP")
        if result.has_clashes:
            clash = result.clashes[0]
            self.assertIn("atom", clash)
            self.assertIn("residue", clash)
            self.assertIn("distance", clash)
            self.assertIn("overlap", clash)
            self.assertGreater(clash["overlap"], 0.0)

    def test_gly_to_large_uses_ca(self):
        """GLY has no CB; predictor should fall back to CA."""
        # Residue 33 is GLY in chain A of 2BEG
        result = self.predictor.predict(chain_id="A", residue_id=33, new_aa="TRP")
        self.assertEqual(result.original_aa, "GLY")
        # GLY->TRP is a big change, should have neighbors at minimum
        self.assertGreater(result.neighbor_count, 0)

    def test_case_insensitive_new_aa(self):
        """The new_aa parameter should be case-insensitive."""
        result = self.predictor.predict(chain_id="A", residue_id=17, new_aa="ala")
        self.assertEqual(result.new_aa, "ALA")


class TestVDWRadii(unittest.TestCase):
    """Tests for VDW radii lookup."""

    def test_known_elements(self):
        self.assertAlmostEqual(VDW_RADII["C"], 1.70)
        self.assertAlmostEqual(VDW_RADII["N"], 1.55)
        self.assertAlmostEqual(VDW_RADII["O"], 1.52)
        self.assertAlmostEqual(VDW_RADII["S"], 1.80)

    def test_sidechain_radii_complete(self):
        """All 20 standard amino acids should have a side-chain radius."""
        for aa in STANDARD_AA_CODES:
            self.assertIn(aa, SIDECHAIN_MAX_RADIUS)

    def test_gly_radius_zero(self):
        self.assertAlmostEqual(SIDECHAIN_MAX_RADIUS["GLY"], 0.0)


class TestSidechainHeavyAtomCount(unittest.TestCase):
    """Tests for the SIDECHAIN_HEAVY_ATOM_COUNT dictionary."""

    def test_all_standard_aa_present(self):
        """Every standard amino acid must have a heavy-atom count entry."""
        for aa in STANDARD_AA_CODES:
            self.assertIn(aa, SIDECHAIN_HEAVY_ATOM_COUNT)

    def test_gly_has_zero_sidechain_atoms(self):
        self.assertEqual(SIDECHAIN_HEAVY_ATOM_COUNT["GLY"], 0)

    def test_ala_has_one_sidechain_atom(self):
        self.assertEqual(SIDECHAIN_HEAVY_ATOM_COUNT["ALA"], 1)

    def test_trp_is_largest(self):
        """TRP should have the most side-chain heavy atoms (10)."""
        self.assertEqual(SIDECHAIN_HEAVY_ATOM_COUNT["TRP"], 10)
        for count in SIDECHAIN_HEAVY_ATOM_COUNT.values():
            self.assertLessEqual(count, SIDECHAIN_HEAVY_ATOM_COUNT["TRP"])

    def test_all_counts_are_non_negative_ints(self):
        for aa, count in SIDECHAIN_HEAVY_ATOM_COUNT.items():
            self.assertIsInstance(count, int, f"{aa} count is not int")
            self.assertGreaterEqual(count, 0, f"{aa} count is negative")

    def test_heavy_atom_change_on_result(self):
        """MutationImpactResult should expose the heavy-atom count change."""
        predictor = MutationImpactPredictor(PDB_FILE)
        result = predictor.predict(chain_id="A", residue_id=30, new_aa="TRP")
        expected = (
            SIDECHAIN_HEAVY_ATOM_COUNT["TRP"]
            - SIDECHAIN_HEAVY_ATOM_COUNT["ALA"]
        )
        self.assertEqual(result.heavy_atom_count_change, expected)


class TestStandardAACodes(unittest.TestCase):
    """Tests for the STANDARD_AA_CODES validation dictionary."""

    def test_contains_20_entries(self):
        self.assertEqual(len(STANDARD_AA_CODES), 20)

    def test_matches_biopython_protein_letters(self):
        """STANDARD_AA_CODES must agree with Bio.Data.PDBData."""
        from Bio.Data.PDBData import protein_letters_3to1
        self.assertEqual(set(STANDARD_AA_CODES.keys()),
                         set(protein_letters_3to1.keys()))
        for code3, code1 in STANDARD_AA_CODES.items():
            self.assertEqual(code1, protein_letters_3to1[code3])

    def test_validate_aa_accepts_standard(self):
        for code in STANDARD_AA_CODES:
            self.assertEqual(_validate_aa(code), code)

    def test_validate_aa_case_insensitive(self):
        self.assertEqual(_validate_aa("ala"), "ALA")
        self.assertEqual(_validate_aa("Trp"), "TRP")

    def test_validate_aa_rejects_nonstandard(self):
        for bad in ("XYZ", "MSE", "", "123", "ALAN"):
            with self.assertRaises(PDBException):
                _validate_aa(bad)

    def test_validate_aa_error_lists_valid_codes(self):
        """The error message should list valid codes to help the user."""
        with self.assertRaises(PDBException) as ctx:
            _validate_aa("FOO")
        msg = str(ctx.exception)
        self.assertIn("ALA", msg)
        self.assertIn("TRP", msg)


if __name__ == "__main__":
    unittest.main()
