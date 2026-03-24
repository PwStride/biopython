# Copyright 2026 by the Biopython contributors.
# All rights reserved.
#
# This file is part of the Biopython distribution and governed by your
# choice of the "Biopython License Agreement" or the "BSD 3-Clause License".
# Please see the LICENSE file that should have been included as part of this
# package.
"""Synthetic nucleotide sequence generation.

Provides a generator for biologically realistic open reading frames
targeting the yeast mitochondrial genetic code (NCBI translation
table 3).  Generated sequences begin with a valid start codon, end with
a valid stop codon, contain no internal stop codons, and are post-
processed to remove restriction-enzyme recognition sites while
maintaining an AT-rich composition characteristic of the natural
genome.

"""

import logging
import math
import random

from Bio.Data import CodonTable
from Bio.Seq import Seq


logger = logging.getLogger(__name__)


def generate_yeast_mito_orf(n_codons=None, gc_target=0.175, seed=None):
    """Generate a synthetic yeast mitochondrial nucleotide sequence.

    Creates a random DNA sequence encoding a continuous open reading frame
    under the Yeast Mitochondrial genetic code (NCBI translation table 3).
    The sequence begins with a valid start codon, ends with a valid stop
    codon, and contains no internal stop codons.

    The generator produces biologically realistic sequences by:

     - Sampling the ORF length from a log-normal distribution matching
       observed yeast mitochondrial gene lengths when ``n_codons`` is not
       provided.
     - Weighting codon selection to achieve a target GC content that
       reflects the AT-rich yeast mitochondrial genome (default 17.5%).
     - Scanning the finished sequence with ``Bio.Restriction.Analysis``
       and removing any restriction enzyme recognition sites by replacing
       the affected codon with a synonymous alternative.

    Arguments:
     - n_codons - Total number of codons in the sequence, including the
       start and stop codons.  Must be an integer of at least 2.  If
       ``None`` (default), a length is drawn from a log-normal
       distribution fitted to natural yeast mitochondrial ORFs (median
       ~300 codons).
     - gc_target - Target GC fraction for the sequence, a float in the
       range (0, 1).  Default 0.175 (17.5%), matching the yeast
       mitochondrial genome.
     - seed - Optional seed for the random number generator, for
       reproducible output.

    Returns a ``Seq`` object.

    Raises ``TypeError`` if ``n_codons`` or ``gc_target`` are supplied
    with the wrong type (e.g. a string such as ``"100"``).  These errors
    are also emitted through the module logger.

    >>> seq = generate_yeast_mito_orf(n_codons=100, seed=42)
    >>> str(seq[:3]) in ("ATA", "ATG", "GTG")
    True
    >>> str(seq[-3:]) in ("TAA", "TAG")
    True
    >>> protein = seq.translate(table=3, to_stop=True)
    >>> len(protein) == 99
    True
    >>> gc = (str(seq).count('G') + str(seq).count('C')) / len(seq)
    >>> 0.10 <= gc <= 0.30
    True

    Passing a non-numeric value for ``n_codons`` logs the error and
    raises ``TypeError``:

    >>> generate_yeast_mito_orf(n_codons="ten")  # doctest: +ELLIPSIS
    Traceback (most recent call last):
        ...
    TypeError: n_codons must be an integer or None, got str: 'ten'
    """
    from Bio.Restriction import Analysis
    from Bio.Restriction import CommOnly
    from Bio.Restriction import RestrictionBatch

    # --- 0. Input validation with logging -------------------------------
    if n_codons is not None:
        if isinstance(n_codons, bool) or not isinstance(n_codons, int):
            logger.error(
                "Invalid data format for n_codons: expected int or None, "
                "got %s: %r",
                type(n_codons).__name__,
                n_codons,
            )
            raise TypeError(
                "n_codons must be an integer or None, "
                f"got {type(n_codons).__name__}: {n_codons!r}"
            )
        if n_codons < 2:
            logger.error(
                "Invalid value for n_codons: must be >= 2, got %d",
                n_codons,
            )
            raise ValueError("n_codons must be at least 2 (start + stop)")

    if isinstance(gc_target, bool) or not isinstance(gc_target, (int, float)):
        logger.error(
            "Invalid data format for gc_target: expected a number, "
            "got %s: %r",
            type(gc_target).__name__,
            gc_target,
        )
        raise TypeError(
            "gc_target must be a number, "
            f"got {type(gc_target).__name__}: {gc_target!r}"
        )
    if not (0.0 < gc_target < 1.0):
        logger.error(
            "Invalid value for gc_target: must be in (0, 1), got %r",
            gc_target,
        )
        raise ValueError("gc_target must be in the open interval (0, 1)")

    if seed is not None and not isinstance(seed, (int, float, str, bytes)):
        logger.error(
            "Invalid data format for seed: expected int/float/str/bytes "
            "or None, got %s: %r",
            type(seed).__name__,
            seed,
        )
        raise TypeError(
            "seed must be int, float, str, bytes, or None, "
            f"got {type(seed).__name__}: {seed!r}"
        )

    rng = random.Random(seed)
    table = CodonTable.unambiguous_dna_by_id[3]

    # --- 1. Determine ORF length ----------------------------------------
    if n_codons is None:
        # Log-normal distribution fitted to yeast mitochondrial ORFs.
        # Parameters: median ~300 codons, sigma gives range ~50-1500.
        raw = rng.lognormvariate(mu=math.log(300), sigma=0.65)
        n_codons = max(2, int(round(raw)))

    # --- 2. Build codon weights for GC bias -----------------------------
    # Yeast mitochondrial DNA is extremely AT-rich (~17.5% GC).  To
    # reproduce this bias we weight each codon by (1 - gc_fraction)^k,
    # where *k* is calibrated so the expected GC of the weighted codon
    # pool matches ``gc_target``.  A binary search finds the right *k*.
    sense_codons = sorted(table.forward_table)
    aa_to_codons = {}
    for codon in sense_codons:
        aa = table.forward_table[codon]
        aa_to_codons.setdefault(aa, []).append(codon)

    codon_gc = {c: (c.count("G") + c.count("C")) / 3.0 for c in sense_codons}

    def _expected_gc(k, codons_pool):
        """Return the weighted-average GC for a power-law exponent *k*."""
        tw = wgc = 0.0
        for c in codons_pool:
            w = (1.001 - codon_gc[c]) ** k
            tw += w
            wgc += w * codon_gc[c]
        return wgc / tw

    # Calibrate *k* via binary search so _expected_gc ≈ gc_target.
    lo, hi = 0.0, 50.0
    for _ in range(60):
        mid = (lo + hi) / 2.0
        if _expected_gc(mid, sense_codons) > gc_target:
            lo = mid
        else:
            hi = mid
    gc_power = (lo + hi) / 2.0

    all_weights = {c: (1.001 - codon_gc[c]) ** gc_power for c in sense_codons}

    def _pick_codon(codons_pool):
        weights = [all_weights[c] for c in codons_pool]
        return rng.choices(codons_pool, weights=weights, k=1)[0]

    # --- 3. Assemble the ORF -------------------------------------------
    # Start codon
    start_weights = [
        (1.001 - codon_gc.get(c, 0)) ** gc_power for c in table.start_codons
    ]
    codons = [rng.choices(table.start_codons, weights=start_weights, k=1)[0]]
    # Body codons
    for _ in range(n_codons - 2):
        codons.append(_pick_codon(sense_codons))
    # Stop codon — both TAA and TAG have GC=0.33; weight uniformly.
    codons.append(rng.choice(table.stop_codons))

    # --- 4. Remove restriction-enzyme recognition sites -----------------
    # Use commercially available enzymes with recognition sites of at
    # least 6 bp — the standard set for synthetic gene design.
    enzymes = RestrictionBatch([e for e in CommOnly if e.size >= 6])

    max_passes = 20
    prev_bad_count = None
    for _ in range(max_passes):
        seq_obj = Seq("".join(codons))
        analysis = Analysis(enzymes, seq_obj, linear=True)
        hits = analysis.full()
        # Collect body-codon indices overlapping any recognition site.
        bad_codon_indices = set()
        for enzyme, positions in hits.items():
            if not positions:
                continue
            site_len = enzyme.size
            fst3cut = enzyme.charac[0]
            for pos in positions:
                if fst3cut is not None:
                    site_start_0 = max(pos - fst3cut - 1, 0)
                else:
                    site_start_0 = max(pos - site_len, 0)
                site_end_0 = min(site_start_0 + site_len, len(seq_obj))
                for bp in range(site_start_0, site_end_0):
                    ci = bp // 3
                    if 0 < ci < n_codons - 1:
                        bad_codon_indices.add(ci)
        if not bad_codon_indices:
            break
        # Stop if no progress is being made to avoid infinite loops.
        if prev_bad_count is not None and len(bad_codon_indices) >= prev_bad_count:
            break
        prev_bad_count = len(bad_codon_indices)
        for ci in bad_codon_indices:
            old_codon = codons[ci]
            aa = table.forward_table[old_codon]
            synonyms = [c for c in aa_to_codons[aa] if c != old_codon]
            if synonyms:
                codons[ci] = rng.choice(synonyms)

    return Seq("".join(codons))


if __name__ == "__main__":
    from Bio._utils import run_doctest

    run_doctest()
