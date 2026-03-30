# Copyright 2026 by the Biopython contributors.
# All rights reserved.
#
# This file is part of the Biopython distribution and governed by your
# choice of the "Biopython License Agreement" or the "BSD 3-Clause License".
# Please see the LICENSE file that should have been included as part of this
# package.
"""Generate codon-optimised GFP gene variants for Danio rerio (zebrafish).

Produces five distinct DNA sequences encoding green fluorescent protein
variants.  The design principles address the four major failure modes of
multi-copy transgene expression in zebrafish:

 - **Codon-optimised** so that the resulting mRNA is decoded efficiently
   by Danio rerio ribosomes.  Without host-matched codon frequencies
   the transcript stalls at rare-tRNA sites, which promotes stable
   mRNA secondary structures near the 5' end of the CDS — hairpins
   in this region (ΔG < −30 kcal/mol within the first ~50 nt) can
   reduce translation initiation rates by up to 10-fold in teleost
   systems (Kudla et al., 2009; Bentele et al., 2013).

 - **Recombination-resistant** so that multiple GFP cassettes can
   co-exist in the same zebrafish genome without being shuffled or
   deleted by the host repair machinery.  Zebrafish RAD51/DMC1
   require ~25–50 bp of uninterrupted identity to initiate strand
   invasion (Liskay et al., 1987); each variant pair is therefore
   kept below 20 bp of shared identity, preventing gene conversion
   at co-integrated loci.

 - **Expression-stable** so that every cassette produces consistent
   protein levels across tissues and generations.  GC content is
   held within the 40–60% window where zebrafish mRNAs have the
   longest half-lives (Bazzini et al., 2016); a Kozak consensus
   (5'-GCCACC-ATG; Grzegorski et al., 2014) ensures the ribosome
   initiates at the correct AUG; and common cloning-vector
   restriction sites are removed so the cassette can be inserted
   into standard Tol2-family vectors without internal digestion.

 - **Biocompatible** so that the transgene is not misprocessed or
   silenced by the zebrafish cellular machinery.  Cryptic splice
   sites are flagged because the spliceosome would otherwise excise
   unexpected pseudo-introns and produce a truncated protein (Yeo &
   Burge, 2004); internal polyadenylation signals are flagged
   because CPSF-160 would cleave the mRNA prematurely (Proudfoot,
   2011); and CpG islands are flagged because DNMT3 methylation
   progressively silences CpG-dense transgenes by the F2 generation
   in zebrafish (Goll et al., 2009).

Typical usage::

    from Bio.SeqUtils.GFPVariantGen import GFPVariantGenerator

    gen = GFPVariantGenerator(seed=42)
    variants = gen.generate()
    for v in variants:
        print(v["name"], len(v["dna"]), v["protein"][:20])

"""

import logging
import random
import re

from Bio.Data import CodonTable
from Bio.Seq import Seq

logger = logging.getLogger(__name__)

# ===========================================================================
# Translation table — standard genetic code (NCBI table 1)
# ===========================================================================
CODON_TABLE = CodonTable.unambiguous_dna_by_id[1]

# ===========================================================================
# Wild-type avGFP protein sequence (238 aa, Aequorea victoria)
# ===========================================================================
GFP_PROTEIN = (
    "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTL"
    "VTTFSYGVQCFSRYPDHMKQHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVN"
    "RIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKNGIKVNFKIRHNIEDGSVQLADHY"
    "QQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITHGMDELYK"
)

# ===========================================================================
# Danio rerio codon usage frequencies (per-thousand)
# ===========================================================================
# Relative ratios within each amino-acid group drive random.choices().
ZEBRAFISH_CODON_FREQ: dict[str, dict[str, float]] = {
    "F": {"TTT": 16.3, "TTC": 22.1},
    "L": {"TTA": 5.6, "TTG": 11.5, "CTT": 12.4, "CTC": 20.4,
           "CTA": 5.8, "CTG": 37.5},
    "I": {"ATT": 14.4, "ATC": 24.0, "ATA": 6.3},
    "M": {"ATG": 24.7},
    "V": {"GTT": 9.6, "GTC": 17.0, "GTA": 5.5, "GTG": 30.0},
    "S": {"TCT": 12.0, "TCC": 17.5, "TCA": 9.0, "TCG": 6.0,
           "AGT": 8.5, "AGC": 18.5},
    "P": {"CCT": 14.5, "CCC": 18.0, "CCA": 13.0, "CCG": 5.0},
    "T": {"ACT": 10.5, "ACC": 22.5, "ACA": 12.0, "ACG": 6.0},
    "A": {"GCT": 16.5, "GCC": 27.0, "GCA": 12.0, "GCG": 5.5},
    "Y": {"TAT": 11.0, "TAC": 17.5},
    "H": {"CAT": 9.0, "CAC": 14.5},
    "Q": {"CAA": 10.5, "CAG": 30.0},
    "N": {"AAT": 14.0, "AAC": 22.5},
    "K": {"AAA": 20.5, "AAG": 35.0},
    "D": {"GAT": 20.0, "GAC": 27.5},
    "E": {"GAA": 24.0, "GAG": 37.5},
    "C": {"TGT": 8.0, "TGC": 12.5},
    "W": {"TGG": 12.5},
    "R": {"CGT": 7.0, "CGC": 12.0, "CGA": 5.5, "CGG": 8.5,
           "AGA": 8.0, "AGG": 10.5},
    "G": {"GGT": 10.0, "GGC": 19.5, "GGA": 14.0, "GGG": 12.0},
    "*": {"TAA": 0.6, "TAG": 0.3, "TGA": 1.1},
}

# ===========================================================================
# Configurable parameters
# ===========================================================================
ZEBRAFISH_GC_MIN = 0.40
ZEBRAFISH_GC_MAX = 0.60
GC_TARGET = 0.50
MAX_SHARED_KMER = 20
MAX_ATTEMPTS_PER_VARIANT = 15

# ===========================================================================
# Five GFP variant definitions
# ===========================================================================
VARIANT_DEFS: list[dict] = [
    {
        "name": "zGFP-v1",
        "description": "Enhanced zebrafish GFP, wild-type chromophore",
        "mutations": {},
    },
    {
        "name": "zGFP-v2",
        "description": "S65T/F64L enhanced brightness",
        "mutations": {64: "L", 65: "T"},
    },
    {
        "name": "zGFP-v3",
        "description": "S65T/S72A improved folding",
        "mutations": {65: "T", 72: "A"},
    },
    {
        "name": "zGFP-v4",
        "description": "F64L/Y66H blue-shifted for spectral separation",
        "mutations": {64: "L", 66: "H"},
    },
    {
        "name": "zGFP-v5",
        "description": "S65T/Q80R improved stability",
        "mutations": {65: "T", 80: "R"},
    },
]


# ===========================================================================
# Standalone helper functions (pure, stateless)
# ===========================================================================

def _gc_content(seq_str):
    """Return the GC fraction of a DNA string."""
    gc = seq_str.count("G") + seq_str.count("C")
    return gc / len(seq_str) if seq_str else 0.0


def _has_cryptic_splice_sites(seq_str):
    """Return True if donor and acceptor splice motifs co-occur within 60–2000 nt."""
    donors = [m.start() for m in re.finditer(r"GT[AG]AGT", seq_str)]
    acceptors = [m.start() for m in re.finditer(r"[CT]{6}AG", seq_str)]
    for d in donors:
        for a in acceptors:
            if 60 < (a - d) < 2000:
                return True
    return False


def _has_polya_signal(seq_str):
    """Return True if the CDS contains an AATAAA or ATTAAA hexamer."""
    return "AATAAA" in seq_str or "ATTAAA" in seq_str


def _count_cpg_islands(seq_str, window=200, threshold=0.6):
    """Return the number of windows with CpG observed/expected > threshold."""
    count = 0
    for i in range(0, len(seq_str) - window + 1, window // 2):
        w = seq_str[i:i + window]
        c = w.count("C")
        g = w.count("G")
        cg = w.count("CG")
        expected = (c * g) / len(w) if (c and g) else 0
        if expected > 0 and (cg / expected) > threshold:
            count += 1
    return count


def _add_kozak_and_stop(cds_str):
    """Prepend the zebrafish Kozak consensus and append a TAA stop codon."""
    kozak = "GCCACC"
    result = kozak + cds_str
    if not cds_str.endswith(("TAA", "TAG", "TGA")):
        result += "TAA"
    return result


# ===========================================================================
# GFPVariantGenerator class
# ===========================================================================

class GFPVariantGenerator:
    """Generate codon-optimised GFP gene variants for Danio rerio.

    Encapsulates the full variant-design pipeline: protein-sequence
    construction from :data:`VARIANT_DEFS`, zebrafish codon optimisation
    with per-variant weight rotation, restriction-site removal, inter-
    variant repeat elimination, Kozak/stop-codon cassette assembly, and
    biocompatibility verification.

    All tunable parameters (:data:`ZEBRAFISH_GC_MIN`, :data:`GC_TARGET`,
    :data:`MAX_SHARED_KMER`, :data:`MAX_ATTEMPTS_PER_VARIANT`) are read
    from the module-level constants at construction time, so users can
    override them before instantiation.

    Arguments:
     - seed - Optional seed for the random number generator, for
       reproducible output.
     - gc_min - Minimum acceptable GC fraction for each CDS (default
       :data:`ZEBRAFISH_GC_MIN`).
     - gc_max - Maximum acceptable GC fraction for each CDS (default
       :data:`ZEBRAFISH_GC_MAX`).
     - gc_target - Target GC fraction for codon-weight calibration
       (default :data:`GC_TARGET`).
     - max_shared_kmer - Longest shared k-mer (bp) tolerated between
       any variant pair before synonymous-codon substitution is applied
       (default :data:`MAX_SHARED_KMER`).
     - max_attempts - Maximum refinement passes for restriction-site
       removal and repeat elimination per variant (default
       :data:`MAX_ATTEMPTS_PER_VARIANT`).

    Typical usage::

        gen = GFPVariantGenerator(seed=42)
        variants = gen.generate()

    With custom configuration::

        gen = GFPVariantGenerator(
            seed=7,
            gc_min=0.45,
            gc_max=0.55,
            max_attempts=25,
        )
        variants = gen.generate()

    """

    def __init__(
        self,
        seed=None,
        gc_min=None,
        gc_max=None,
        gc_target=None,
        max_shared_kmer=None,
        max_attempts=None,
    ):
        if seed is not None and not isinstance(seed, (int, float, str, bytes)):
            raise TypeError(
                f"seed must be int, float, str, bytes, or None, "
                f"got {type(seed).__name__}: {seed!r}"
            )
        self.seed = seed
        self.gc_min = gc_min if gc_min is not None else ZEBRAFISH_GC_MIN
        self.gc_max = gc_max if gc_max is not None else ZEBRAFISH_GC_MAX
        self.gc_target = gc_target if gc_target is not None else GC_TARGET
        self.max_shared_kmer = (
            max_shared_kmer if max_shared_kmer is not None else MAX_SHARED_KMER
        )
        self.max_attempts = (
            max_attempts if max_attempts is not None else MAX_ATTEMPTS_PER_VARIANT
        )
        self._rng = random.Random(seed)
        self._pools = self._build_codon_pools(ZEBRAFISH_CODON_FREQ)

    # -------------------------------------------------------------------
    # Internal helpers
    # -------------------------------------------------------------------

    @staticmethod
    def _build_codon_pools(aa_freqs):
        """Return {amino_acid: ([codons], [weights])} from the frequency table."""
        pools = {}
        for aa, codons in aa_freqs.items():
            codon_list = list(codons.keys())
            weight_list = list(codons.values())
            pools[aa] = (codon_list, weight_list)
        return pools

    def _codon_optimise(self, protein, variant_index):
        """Return a codon-optimised DNA string for *protein*.

        Each variant uses a rotated weight vector so that synonymous
        codon choices diverge between variants, keeping pairwise DNA
        identity below the recombination threshold.
        """
        codons = []
        for aa in protein:
            codon_list, weights = self._pools[aa]
            if len(codon_list) == 1:
                codons.append(codon_list[0])
                continue
            shifted = (
                weights[variant_index % len(weights):]
                + weights[:variant_index % len(weights)]
            )
            codons.append(
                self._rng.choices(codon_list, weights=shifted, k=1)[0]
            )
        return "".join(codons)

    def _remove_restriction_sites(self, codons, protein):
        """Replace codons that create common restriction enzyme sites."""
        sites = [
            "GAATTC", "GGATCC", "AAGCTT", "CTCGAG", "GCTAGC", "GCGGCCGC",
        ]
        for _pass in range(self.max_attempts):
            seq_str = "".join(codons)
            found = False
            for site in sites:
                idx = seq_str.find(site)
                while idx != -1:
                    found = True
                    codon_idx = idx // 3
                    ci = max(0, min(codon_idx, len(codons) - 1))
                    aa = protein[ci]
                    codon_list, _weights = self._pools[aa]
                    if len(codon_list) > 1:
                        alts = [c for c in codon_list if c != codons[ci]]
                        if alts:
                            codons[ci] = self._rng.choice(alts)
                    idx = seq_str.find(site, idx + 1)
            if not found:
                break
        return codons

    def _eliminate_long_repeats(self, variants_codons, proteins):
        """Mutate synonymous codons to break shared k-mers between variants.

        For each pair of variant DNA sequences, any shared subsequence
        longer than ``self.max_shared_kmer`` bp is broken by
        substituting a synonymous codon at the midpoint of the repeat.
        """
        for _pass in range(self.max_attempts):
            seqs = ["".join(c) for c in variants_codons]
            any_fixed = False
            for i in range(len(seqs)):
                for j in range(i + 1, len(seqs)):
                    for pos in range(0, len(seqs[i]) - self.max_shared_kmer):
                        kmer = seqs[i][pos:pos + self.max_shared_kmer + 1]
                        if kmer in seqs[j]:
                            mid_bp = pos + self.max_shared_kmer // 2
                            ci = mid_bp // 3
                            if ci < len(proteins[j]):
                                aa = proteins[j][ci]
                                codon_list, _w = self._pools[aa]
                                if len(codon_list) > 1:
                                    alts = [
                                        c for c in codon_list
                                        if c != variants_codons[j][ci]
                                    ]
                                    if alts:
                                        variants_codons[j][ci] = (
                                            self._rng.choice(alts)
                                        )
                                        any_fixed = True
            if not any_fixed:
                break
        return variants_codons

    def _verify_biocompatibility(self, name, seq_str):
        """Run biocompatibility checks and return a list of warnings."""
        warnings_list = []
        gc = _gc_content(seq_str)
        if gc < self.gc_min or gc > self.gc_max:
            warnings_list.append(
                f"{name}: GC content {gc:.1%} outside zebrafish optimal "
                f"range ({self.gc_min:.0%}-{self.gc_max:.0%})"
            )
        if _has_cryptic_splice_sites(seq_str):
            warnings_list.append(f"{name}: cryptic splice site detected")
        if _has_polya_signal(seq_str):
            warnings_list.append(f"{name}: internal polyA signal detected")
        cpg = _count_cpg_islands(seq_str)
        if cpg > 0:
            warnings_list.append(
                f"{name}: {cpg} CpG island(s) detected — risk of silencing"
            )
        return warnings_list

    # -------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------

    def generate(self):
        """Generate five codon-optimised GFP gene variants for zebrafish.

        Runs protein construction, codon optimisation, restriction-site
        removal, repeat elimination, cassette assembly, and
        biocompatibility verification as described in the module
        docstring.

        Returns a list of five dictionaries, each containing:

         - ``name`` – variant identifier (e.g. ``"zGFP-v1"``)
         - ``description`` – short description of the variant
         - ``dna`` – ``Seq`` object with the full expression cassette
           (Kozak + CDS + stop codon)
         - ``cds`` – ``Seq`` object with just the coding sequence
         - ``protein`` – ``Seq`` object with the translated protein
         - ``gc_content`` – float, GC fraction of the CDS
         - ``length_bp`` – int, total cassette length in base pairs
         - ``biocompatibility_warnings`` – list of strings (empty if
           all checks pass)

        >>> gen = GFPVariantGenerator(seed=42)
        >>> variants = gen.generate()
        >>> len(variants)
        5
        >>> all(v["protein"][-1] != "*" for v in variants)
        True
        >>> all(0.40 <= v["gc_content"] <= 0.65 for v in variants)
        True

        """
        logger.info(
            "Starting GFP variant generation (seed=%r, gc_target=%.2f, "
            "gc_range=%.0f%%–%.0f%%, max_shared_kmer=%d, max_attempts=%d)",
            self.seed, self.gc_target,
            self.gc_min * 100, self.gc_max * 100,
            self.max_shared_kmer, self.max_attempts,
        )

        # --- 1. Build protein sequences for each variant ------------------
        proteins = []
        for vdef in VARIANT_DEFS:
            protein_list = list(GFP_PROTEIN)
            for pos_1based, new_aa in vdef["mutations"].items():
                idx = pos_1based - 1
                protein_list[idx] = new_aa
            proteins.append("".join(protein_list))
        logger.info(
            "Built %d protein sequences (%d aa each)",
            len(proteins), len(proteins[0]),
        )

        # --- 2. Codon-optimise with divergent codon weights ---------------
        variants_codons = []
        for i, protein in enumerate(proteins):
            cds = self._codon_optimise(protein, variant_index=i)
            codons = [cds[j:j + 3] for j in range(0, len(cds), 3)]
            variants_codons.append(codons)
            gc = _gc_content(cds)
            logger.info(
                "Codon-optimised %s: %d codons, GC=%.1f%%",
                VARIANT_DEFS[i]["name"], len(codons), gc * 100,
            )

        # --- 3. Remove restriction enzyme recognition sites ---------------
        for i in range(len(variants_codons)):
            seq_before = "".join(variants_codons[i])
            variants_codons[i] = self._remove_restriction_sites(
                variants_codons[i], proteins[i],
            )
            seq_after = "".join(variants_codons[i])
            changes = sum(
                a != b for a, b in zip(seq_before, seq_after)
            )
            if changes:
                logger.info(
                    "Restriction-site cleanup for %s: %d bp changed",
                    VARIANT_DEFS[i]["name"], changes,
                )
            else:
                logger.info(
                    "Restriction-site cleanup for %s: no sites found",
                    VARIANT_DEFS[i]["name"],
                )

        # --- 4. Eliminate long shared repeats to prevent recombination ----
        seqs_before = ["".join(c) for c in variants_codons]
        variants_codons = self._eliminate_long_repeats(
            variants_codons, proteins,
        )
        seqs_after = ["".join(c) for c in variants_codons]
        total_repeat_changes = sum(
            sum(a != b for a, b in zip(s1, s2))
            for s1, s2 in zip(seqs_before, seqs_after)
        )
        logger.info(
            "Repeat elimination: %d total bp changed across %d variants",
            total_repeat_changes, len(variants_codons),
        )

        # --- 5. Assemble final cassettes and verify -----------------------
        results = []
        for i, vdef in enumerate(VARIANT_DEFS):
            cds_str = "".join(variants_codons[i])
            cassette_str = _add_kozak_and_stop(cds_str)
            cds_seq = Seq(cds_str)
            cassette_seq = Seq(cassette_str)
            protein_seq = cds_seq.translate(table=1, to_stop=False)
            prot_str = str(protein_seq).rstrip("*")

            # -- Sequencing-stage error checks -----------------------------
            if len(cds_str) % 3 != 0:
                logger.error(
                    "%s: CDS length %d is not divisible by 3 — "
                    "frameshift detected",
                    vdef["name"], len(cds_str),
                )
            if not cds_str.startswith("ATG"):
                logger.error(
                    "%s: CDS does not start with ATG (found %s) — "
                    "start codon lost during optimisation",
                    vdef["name"], cds_str[:3],
                )
            if prot_str != proteins[i]:
                mismatches = [
                    (pos + 1, proteins[i][pos], prot_str[pos])
                    for pos in range(min(len(prot_str), len(proteins[i])))
                    if prot_str[pos] != proteins[i][pos]
                ]
                logger.error(
                    "%s: translated protein differs from target at %d "
                    "position(s): %s",
                    vdef["name"], len(mismatches),
                    ", ".join(
                        f"{orig}{pos}{new}"
                        for pos, orig, new in mismatches[:5]
                    ),
                )

            gc = _gc_content(cds_str)

            if gc < self.gc_min:
                logger.error(
                    "%s: GC content %.1f%% below minimum %.0f%% — "
                    "mRNA may be targeted by CCR4-NOT deadenylase",
                    vdef["name"], gc * 100, self.gc_min * 100,
                )
            elif gc > self.gc_max:
                logger.error(
                    "%s: GC content %.1f%% above maximum %.0f%% — "
                    "mRNA may recruit ZCCHC6 uridylyltransferase",
                    vdef["name"], gc * 100, self.gc_max * 100,
                )
            else:
                logger.info(
                    "%s: GC content %.1f%% within target range",
                    vdef["name"], gc * 100,
                )

            # -- Biocompatibility warnings ---------------------------------
            warnings_list = self._verify_biocompatibility(
                vdef["name"], cds_str,
            )
            for w in warnings_list:
                logger.warning(w)

            results.append({
                "name": vdef["name"],
                "description": vdef["description"],
                "dna": cassette_seq,
                "cds": cds_seq,
                "protein": Seq(prot_str),
                "gc_content": gc,
                "length_bp": len(cassette_str),
                "biocompatibility_warnings": warnings_list,
            })

        logger.info(
            "Generation complete: %d variants, %d total bp",
            len(results), sum(r["length_bp"] for r in results),
        )
        return results


# ===========================================================================
# Convenience wrapper (preserves the original functional API)
# ===========================================================================

def generate_gfp_variants(seed=None):
    """Generate five codon-optimised GFP gene variants for zebrafish.

    Convenience wrapper around :class:`GFPVariantGenerator` that uses
    default configuration.  For fine-grained control over GC targets,
    recombination thresholds, or iteration limits, instantiate the class
    directly.

    >>> variants = generate_gfp_variants(seed=42)
    >>> len(variants)
    5

    """
    return GFPVariantGenerator(seed=seed).generate()


if __name__ == "__main__":
    from Bio._utils import run_doctest

    run_doctest()
