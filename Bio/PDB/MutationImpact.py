# Copyright 2026 by the Biopython contributors. All rights reserved.
#
# This file is part of the Biopython distribution and governed by your
# choice of the "Biopython License Agreement" or the "BSD 3-Clause License".
# Please see the LICENSE file that should have been included as part of this
# package.

"""Predict whether a point mutation will destabilize a protein structure.

This module provides a :class:`MutationImpactPredictor` that loads a local PDB
file, identifies a target residue, and evaluates whether replacing it with a
different amino acid would introduce steric clashes with neighboring atoms.

Typical usage::

    from Bio.PDB.MutationImpact import MutationImpactPredictor

    predictor = MutationImpactPredictor("structure.pdb")
    result = predictor.predict(chain_id="A", residue_id=42, new_aa="TRP")
    print(result)

"""

import numpy as np

from Bio.Data.PDBData import protein_letters_3to1
from Bio.PDB.NeighborSearch import NeighborSearch
from Bio.PDB.PDBExceptions import PDBException
from Bio.PDB.PDBParser import PDBParser
from Bio.PDB.Polypeptide import is_aa
from Bio.PDB.Residue import Residue

STANDARD_AA_CODES = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

VDW_RADII: dict[str, float] = {
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "S": 1.80,
    "H": 1.20,
    "SE": 1.90,
}

SIDECHAIN_MAX_RADIUS: dict[str, float] = {
    "ALA": 1.5,
    "ARG": 6.5,
    "ASN": 3.5,
    "ASP": 3.5,
    "CYS": 2.5,
    "GLN": 4.5,
    "GLU": 4.5,
    "GLY": 0.0,
    "HIS": 4.5,
    "ILE": 3.0,
    "LEU": 3.5,
    "LYS": 5.5,
    "MET": 4.5,
    "PHE": 5.0,
    "PRO": 2.0,
    "SER": 2.0,
    "THR": 2.5,
    "TRP": 5.5,
    "TYR": 5.5,
    "VAL": 2.5,
}

SIDECHAIN_HEAVY_ATOM_COUNT: dict[str, int] = {
    "ALA": 1,   # CB
    "ARG": 7,   # CB CG CD NE CZ NH1 NH2
    "ASN": 4,   # CB CG OD1 ND2
    "ASP": 4,   # CB CG OD1 OD2
    "CYS": 2,   # CB SG
    "GLN": 5,   # CB CG CD OE1 NE2
    "GLU": 5,   # CB CG CD OE1 OE2
    "GLY": 0,   # no side chain
    "HIS": 6,   # CB CG ND1 CD2 CE1 NE2
    "ILE": 4,   # CB CG1 CG2 CD1
    "LEU": 4,   # CB CG CD1 CD2
    "LYS": 5,   # CB CG CD CE NZ
    "MET": 4,   # CB CG SD CE
    "PHE": 7,   # CB CG CD1 CD2 CE1 CE2 CZ
    "PRO": 3,   # CB CG CD
    "SER": 2,   # CB OG
    "THR": 3,   # CB OG1 CG2
    "TRP": 10,  # CB CG CD1 CD2 NE1 CE2 CE3 CZ2 CZ3 CH2
    "TYR": 8,   # CB CG CD1 CD2 CE1 CE2 CZ OH
    "VAL": 3,   # CB CG1 CG2
}

BACKBONE_ATOMS: set[str] = {"N", "CA", "C", "O"}

DEFAULT_CLASH_TOLERANCE: float = 0.4


class MutationImpactResult:
    """Container for the output of a mutation impact prediction."""

    def __init__(
        self,
        pdb_file: str,
        chain_id: str,
        residue_id: int,
        original_aa: str,
        new_aa: str,
        clashes: list[dict],
        neighbor_count: int,
        sidechain_radius_change: float,
        heavy_atom_count_change: int,
    ) -> None:
        self.pdb_file: str = pdb_file
        self.chain_id: str = chain_id
        self.residue_id: int = residue_id
        self.original_aa: str = original_aa
        self.new_aa: str = new_aa
        self.clashes: list[dict] = clashes
        self.neighbor_count: int = neighbor_count
        self.sidechain_radius_change: float = sidechain_radius_change
        self.heavy_atom_count_change: int = heavy_atom_count_change

    @property
    def has_clashes(self) -> bool:
        """Return True if the mutation would introduce steric clashes."""
        return len(self.clashes) > 0

    @property
    def is_destabilizing(self) -> bool:
        """Return True if the mutation is predicted to break the protein."""
        return self.has_clashes

    def __repr__(self) -> str:
        status = "DESTABILIZING" if self.is_destabilizing else "TOLERATED"
        return (
            f"<MutationImpactResult {self.chain_id}:{self.original_aa}"
            f"{self.residue_id}{self.new_aa} {status} "
            f"clashes={len(self.clashes)}>"
        )

    def summary(self) -> str:
        """Return a human-readable summary string."""
        lines = [
            f"Mutation: {self.original_aa}{self.residue_id}{self.new_aa} "
            f"(chain {self.chain_id})",
            f"Side-chain radius change: "
            f"{self.sidechain_radius_change:+.1f} Å",
            f"Heavy-atom count change: "
            f"{self.heavy_atom_count_change:+d}",
            f"Neighbors within search radius: {self.neighbor_count}",
            f"Steric clashes: {len(self.clashes)}",
        ]
        for clash in self.clashes:
            lines.append(
                f"  - Clash with {clash['atom']} in {clash['residue']} "
                f"(distance {clash['distance']:.2f} Å, "
                f"overlap {clash['overlap']:.2f} Å)"
            )
        status = "DESTABILIZING" if self.is_destabilizing else "TOLERATED"
        lines.append(f"Prediction: {status}")
        return "\n".join(lines)


def _get_vdw_radius(atom) -> float:
    """Return the VDW radius (float, in Å) for *atom* based on its element."""
    element: str = atom.element.strip().upper() if atom.element else "C"
    return VDW_RADII.get(element, 1.70)


def _validate_aa(code: str) -> str:
    """Normalise and validate a three-letter amino acid code.

    Parameters
    ----------
    code : str
        Three-letter amino acid code, case-insensitive.

    Returns
    -------
    str
        Upper-cased three-letter code.

    Raises
    ------
    PDBException
        If *code* is not one of the 20 standard amino acids listed in
        :data:`STANDARD_AA_CODES`.
    """
    code = code.upper().strip()
    if code not in STANDARD_AA_CODES:
        raise PDBException(
            f"'{code}' is not a standard amino acid.  "
            f"Expected one of: {', '.join(sorted(STANDARD_AA_CODES))}."
        )
    return code


class MutationImpactPredictor:
    """Predict whether a single amino-acid substitution introduces steric clashes.

    Protein cores are tightly packed: each side chain sits in a cavity
    shaped by its neighbors.  Replacing a small residue with a bulkier one
    can push atoms closer than the sum of their van der Waals radii,
    creating steric clashes that destabilise the fold.  This predictor
    estimates that risk through the following steps:

    1. **Parse and locate** – The PDB file is parsed once at construction
       time so that multiple mutations can be screened without re-reading
       the file.  The target residue is resolved by chain ID and sequence
       number because PDB numbering is the most common way biologists
       refer to positions.

    2. **Quantify the size change** – The maximum side-chain radius and
       the heavy-atom count of the original and new amino acid are
       compared.  Both metrics matter: radius captures how *far* the new
       side chain extends, while the atom count captures how *densely* it
       fills that volume.

    3. **Search for neighbours** – A KD-tree (:class:`NeighborSearch`)
       finds every non-bonded atom within the new side chain's reach,
       centred on the CB atom (or CA for glycine).  Atoms belonging to
       the residue itself and to directly bonded neighbours (i ± 1) are
       excluded because their close contacts are part of normal covalent
       geometry, not steric clashes.

    4. **Evaluate clashes** – For each neighbour atom, the minimum
       possible gap between it and any atom of the new side chain is
       estimated.  If that gap is smaller than the negative clash
       tolerance, a steric clash is recorded.
    """

    def __init__(self, pdb_file: str, structure_id: str = "structure") -> None:
        self.pdb_file: str = pdb_file
        parser = PDBParser(QUIET=True)
        self.structure = parser.get_structure(structure_id, pdb_file)

    def predict(
        self,
        chain_id: str,
        residue_id: int,
        new_aa: str,
        model_id: int = 0,
        clash_tolerance: float = DEFAULT_CLASH_TOLERANCE,
    ) -> MutationImpactResult:
        """Predict impact of mutating a residue.

        :param chain_id: single-character chain identifier (e.g. ``"A"``)
        :type chain_id: str
        :param residue_id: PDB residue sequence number
        :type residue_id: int
        :param new_aa: three-letter code of the new amino acid (e.g. ``"TRP"``)
        :type new_aa: str
        :param model_id: model index inside the PDB file (default ``0``)
        :type model_id: int
        :param clash_tolerance: allowed VDW overlap in Å before flagging a
            clash (default :data:`DEFAULT_CLASH_TOLERANCE`)
        :type clash_tolerance: float
        :returns: :class:`MutationImpactResult`
        :raises PDBException: if *chain_id* does not exist in the model,
            *residue_id* cannot be found, or *new_aa* is not one of the 20
            standard amino acids in :data:`STANDARD_AA_CODES`.
        """
        new_aa = _validate_aa(new_aa)

        model = self.structure[model_id]
        if chain_id not in model:
            raise PDBException(f"Chain {chain_id} not found in model {model_id}.")

        chain = model[chain_id]

        target = None
        for residue in chain:
            if residue.get_id()[1] == residue_id and is_aa(residue):
                target = residue
                break
        if target is None:
            raise PDBException(
                f"Residue {residue_id} not found in chain {chain_id}."
            )

        original_aa = _validate_aa(target.get_resname())

        if original_aa == new_aa:
            return MutationImpactResult(
                pdb_file=self.pdb_file,
                chain_id=chain_id,
                residue_id=residue_id,
                original_aa=original_aa,
                new_aa=new_aa,
                clashes=[],
                neighbor_count=0,
                sidechain_radius_change=0.0,
                heavy_atom_count_change=0,
            )

        orig_radius: float = SIDECHAIN_MAX_RADIUS[original_aa]
        new_radius: float = SIDECHAIN_MAX_RADIUS[new_aa]
        radius_change: float = new_radius - orig_radius

        orig_heavy: int = SIDECHAIN_HEAVY_ATOM_COUNT[original_aa]
        new_heavy: int = SIDECHAIN_HEAVY_ATOM_COUNT[new_aa]
        heavy_change: int = new_heavy - orig_heavy

        if target.has_id("CB"):
            centre_atom = target["CB"]
        elif target.has_id("CA"):
            centre_atom = target["CA"]
        else:
            raise PDBException(
                f"Residue {residue_id} has no CB or CA atom."
            )
        centre_coord = centre_atom.get_vector().get_array()

        all_atoms = list(model.get_atoms())
        ns = NeighborSearch(all_atoms)

        search_radius = new_radius + max(VDW_RADII.values()) + clash_tolerance
        nearby_atoms = ns.search(centre_coord, search_radius, level="A")

        target_atoms = set(id(a) for a in target.get_unpacked_list())

        bonded_ids: set[int] = set()
        res_list = list(chain.get_residues())
        target_idx = None
        for idx, r in enumerate(res_list):
            if r is target:
                target_idx = idx
                break
        if target_idx is not None:
            if target_idx > 0:
                prev_res = res_list[target_idx - 1]
                for a in prev_res.get_unpacked_list():
                    bonded_ids.add(id(a))
            if target_idx < len(res_list) - 1:
                next_res = res_list[target_idx + 1]
                for a in next_res.get_unpacked_list():
                    bonded_ids.add(id(a))

        clashes = []
        neighbor_count = 0
        for atom in nearby_atoms:
            atom_id = id(atom)
            if atom_id in target_atoms:
                continue
            if atom_id in bonded_ids:
                continue
            neighbor_count += 1

            dist = np.linalg.norm(
                atom.get_vector().get_array() - centre_coord
            )

            neighbor_vdw = _get_vdw_radius(atom)
            min_gap = dist - new_radius - neighbor_vdw
            if min_gap < -clash_tolerance:
                overlap = -(min_gap + clash_tolerance)
                parent = atom.get_parent()
                clashes.append({
                    "atom": atom.get_full_id(),
                    "residue": (
                        f"{parent.get_resname()}{parent.get_id()[1]}"
                        if parent else "?"
                    ),
                    "distance": dist,
                    "overlap": overlap,
                })

        return MutationImpactResult(
            pdb_file=self.pdb_file,
            chain_id=chain_id,
            residue_id=residue_id,
            original_aa=original_aa,
            new_aa=new_aa,
            clashes=clashes,
            neighbor_count=neighbor_count,
            sidechain_radius_change=radius_change,
            heavy_atom_count_change=heavy_change,
        )
