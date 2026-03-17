# Copyright 2025 by the Biopython contributors. All rights reserved.
#
# This file is part of the Biopython distribution and governed by your
# choice of the "Biopython License Agreement" or the "BSD 3-Clause License".
# Please see the LICENSE file that should have been included as part of this
# package.

"""Reference-based multi-sequence alignment consensus utilities.

When several pairwise alignments are combined against a common reference
the resulting MSA loses the match/mismatch pattern line that pairwise
alignments display.  This module exists to restore that signal: it
produces a per-column pattern comparing every query to the reference so
that users can see at a glance which positions are conserved and which
have diverged, without having to inspect each row by eye.
"""

import warnings


def _classify_column(ref_char, query_chars, dash="-"):
    """Classify a single alignment column against the reference character.

    Kept separate from :func:`compute_reference_consensus` so that the
    per-column decision rule lives in one place and both the consensus
    builder and the display formatter apply the same logic.  The symbols
    intentionally mirror the pairwise alignment display so users read
    MSA output the same way they already read pairwise output.

    Returns ``'|'`` for full agreement, ``'-'`` when an indel is
    involved, and ``'.'`` when at least one query substitutes a
    different letter.
    """
    if ref_char == dash:
        return dash
    symbol = "|"
    for query_char in query_chars:
        if query_char == dash:
            return dash
        if query_char != ref_char:
            symbol = "."
    return symbol


def compute_reference_consensus(gapped_rows):
    """Derive a reference-vs-query consensus string from gapped rows.

    This provides a programmatically accessible summary of the combined
    MSA that survives column slicing (it is stored in
    ``column_annotations``), so downstream code can reason about
    conservation without having to re-parse printed output.

    >>> compute_reference_consensus(["ACG-T", "ACGGT", "A---T"])
    '|---|'
    >>> compute_reference_consensus(["ACGT", "ATGT", "ACGT"])
    '|.||'
    """
    consensus_chars = [
        _classify_column(column[0], column[1:])
        for column in zip(*gapped_rows)
    ]
    return "".join(consensus_chars)


def build_reference_pattern_lines(lines, n, m, name_width, position_width):
    """Build display pattern lines from already-formatted sequence lines.

    This recomputes the pattern from the *rendered* characters rather
    than slicing the stored consensus string, so that the displayed
    pattern is guaranteed to line up with the displayed sequences even
    after wrapping, partial-sequence placeholders, or case changes
    introduced by the formatter.  It is the same technique the pairwise
    branch of ``_format_pretty`` uses, kept here so the MSA display
    behaves identically.

    Returns ``(pattern_lines, position)`` where ``position`` is the
    total column count, used by the caller to append the trailing
    column-index label.
    """
    # Sequence characters begin after the name and position columns.
    offset = name_width + position_width
    position = 0
    pattern_lines = []
    for j in range(m):
        ref_chars = lines[j][offset:]
        query_chars_list = [
            lines[i * m + j][offset:] for i in range(1, n)
        ]
        pattern = ""
        for column_chars in zip(ref_chars, *query_chars_list):
            ref_char = column_chars[0]
            # A trailing space marks the end-position label, not a
            # sequence character, so stop scanning this wrapped row.
            if ref_char == " ":
                break
            pattern += _classify_column(ref_char, column_chars[1:])
        pattern_line = "          %9d %s" % (position, pattern)
        pattern_lines.append(pattern_line)
        position += len(pattern)
    return pattern_lines, position


def has_reference_consensus(alignment):
    """Report whether an alignment carries a reference consensus annotation.

    This gates the extra pattern line in ``_format_pretty`` so that
    only alignments built through the reference-combining path change
    their printed form; every other MSA keeps its existing output.  A
    warning is emitted when the annotation attribute is absent so that
    a user who expected the pattern line can tell why it did not
    appear.
    """
    try:
        return "reference_consensus" in alignment.column_annotations
    except AttributeError:
        warnings.warn(
            "Alignment object has no column_annotations attribute; "
            "reference consensus pattern line will not be displayed. "
            "Ensure the alignment was built via "
            "Alignment.from_alignments_with_same_reference().",
            stacklevel=2,
        )
        return False
