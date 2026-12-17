"""smORF Pass 2 — Direct 6-frame ORF scan for short peptides.

Complement to Pyrodigal (Pass 1). Scans for ORFs that gene-callers miss:
- 6-frame translation
- Size filter: 10-50 AA
- Start codon: ATG only (strict for first benchmark)
- No stop codon in frame
- Deduplicates by exact sequence against Pass-1 results

Review note: "erst auf einem Referenz-Biome benchmarken, Recall-Gewinn vs FP-Anstieg messen,
erst danach in Default-Production"
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from Bio import SeqIO
from Bio.Seq import Seq

logger = logging.getLogger(__name__)

# Standard genetic code stop codons
STOP_CODONS = {"TAA", "TAG", "TGA"}


@dataclass
class Pass2ORF:
    """An ORF found by direct 6-frame scan."""
    contig_id: str
    start: int
    end: int
    strand: int  # +1 or -1
    frame: int   # 0, 1, or 2
    sequence: str
    length_aa: int = 0
    source: str = "pass2_6frame"

    def __post_init__(self):
        if self.length_aa == 0:
            self.length_aa = len(self.sequence)


def reverse_complement(seq: str) -> str:
    """Return reverse complement of a DNA sequence."""
    return str(Seq(seq).reverse_complement())


def find_orfs_in_frame(dna_seq: str, contig_id: str, strand: int, frame: int,
                       min_aa: int = 10, max_aa: int = 50) -> List[Pass2ORF]:
    """Find all ATG-initiated ORFs in a single reading frame.

    Args:
        dna_seq: DNA sequence (already reverse-complemented if needed)
        contig_id: Contig identifier
        strand: +1 (forward) or -1 (reverse)
        frame: Reading frame offset (0, 1, or 2)
        min_aa: Minimum peptide length
        max_aa: Maximum peptide length

    Returns:
        List of Pass2ORF objects
    """
    orfs = []
    seq_len = len(dna_seq)

    i = frame
    while i + 2 < seq_len:
        codon = dna_seq[i:i+3]

        if codon == "ATG":
            # Scan forward for stop codon
            protein = []
            j = i + 3
            found_stop = False

            while j + 2 < seq_len:
                next_codon = dna_seq[j:j+3]
                if next_codon in STOP_CODONS:
                    found_stop = True
                    break
                aa = str(Seq(next_codon).translate())
                if aa == "*":
                    found_stop = True
                    break
                protein.append(aa)
                j += 3

            if found_stop and min_aa <= len(protein) <= max_aa:
                aa_seq = "M" + "".join(protein)
                orf = Pass2ORF(
                    contig_id=contig_id,
                    start=i if strand == 1 else seq_len - j,
                    end=j if strand == 1 else seq_len - i,
                    strand=strand,
                    frame=frame,
                    sequence=aa_seq,
                )
                orfs.append(orf)

        i += 3

    return orfs


def scan_contig_6frame(contig_seq: str, contig_id: str,
                       min_aa: int = 10, max_aa: int = 50) -> List[Pass2ORF]:
    """Scan a single contig in all 6 reading frames.

    Args:
        contig_seq: DNA sequence
        contig_id: Contig identifier
        min_aa: Minimum peptide length
        max_aa: Maximum peptide length

    Returns:
        List of all ORFs found across 6 frames
    """
    all_orfs = []
    dna_upper = contig_seq.upper()

    # Forward strand (frames 0, 1, 2)
    for frame in range(3):
        orfs = find_orfs_in_frame(dna_upper, contig_id, strand=1, frame=frame,
                                  min_aa=min_aa, max_aa=max_aa)
        all_orfs.extend(orfs)

    # Reverse strand (frames 0, 1, 2)
    rc_seq = reverse_complement(dna_upper)
    for frame in range(3):
        orfs = find_orfs_in_frame(rc_seq, contig_id, strand=-1, frame=frame,
                                  min_aa=min_aa, max_aa=max_aa)
        all_orfs.extend(orfs)

    return all_orfs


def scan_fasta_6frame(fasta_path: Path, min_aa: int = 10, max_aa: int = 50,
                      max_contigs: Optional[int] = None) -> List[Pass2ORF]:
    """Scan all contigs in a FASTA file using 6-frame translation.

    Args:
        fasta_path: Path to FASTA file
        min_aa: Minimum peptide length
        max_aa: Maximum peptide length
        max_contigs: Limit number of contigs (for testing)

    Returns:
        List of all ORFs found
    """
    all_orfs = []

    for i, record in enumerate(SeqIO.parse(fasta_path, "fasta")):
        if max_contigs and i >= max_contigs:
            break
        orfs = scan_contig_6frame(str(record.seq), record.id, min_aa=min_aa, max_aa=max_aa)
        all_orfs.extend(orfs)

    logger.info(f"Pass-2 6-frame scan: {len(all_orfs)} ORFs from {fasta_path.name}")
    return all_orfs


def merge_pass1_pass2(pass1_sequences: set[str], pass2_orfs: List[Pass2ORF]) -> List[Pass2ORF]:
    """Return Pass-2 ORFs that are NOT already in Pass-1 (dedup by exact sequence).

    Args:
        pass1_sequences: Set of amino acid sequences from Pyrodigal Pass-1
        pass2_orfs: List of Pass2ORF from 6-frame scan

    Returns:
        Only novel Pass-2 ORFs not in Pass-1
    """
    novel = []
    seen = set(pass1_sequences)

    for orf in pass2_orfs:
        if orf.sequence not in seen:
            seen.add(orf.sequence)
            novel.append(orf)

    logger.info(
        f"Pass-2 merge: {len(pass2_orfs)} total, {len(novel)} novel "
        f"(not in Pass-1 set of {len(pass1_sequences)})"
    )
    return novel


# ---------------------------------------------------------------------------
# Public API (task spec signatures)
# ---------------------------------------------------------------------------

def scan_direct_orfs(fasta_path: str | Path, min_aa: int = 10,
                     max_aa: int = 50) -> list[tuple[str, str]]:
    """6-frame ORF scan returning (id, sequence) tuples.

    For nucleotide FASTA: runs 6-frame translation with ATG start codons.
    For protein FASTA (predicted CDS): applies size filter only.

    Args:
        fasta_path: Path to FASTA file (nucleotide or protein).
        min_aa: Minimum peptide length in amino acids.
        max_aa: Maximum peptide length in amino acids.

    Returns:
        List of (id, sequence) tuples.
    """
    fasta_path = Path(fasta_path)
    results: list[tuple[str, str]] = []

    # Detect whether input is protein or nucleotide
    first_record = next(SeqIO.parse(fasta_path, "fasta"), None)
    if first_record is None:
        return results

    sample = str(first_record.seq).upper()
    dna_chars = set("ACGTNRYSWKMBDHV")
    is_nucleotide = len(sample) > 0 and all(c in dna_chars for c in sample)

    if is_nucleotide:
        orfs = scan_fasta_6frame(fasta_path, min_aa=min_aa, max_aa=max_aa)
        for i, orf in enumerate(orfs):
            orf_id = f"{orf.contig_id}_orf{i}_f{orf.frame}s{'+' if orf.strand == 1 else '-'}"
            results.append((orf_id, orf.sequence))
    else:
        # Protein input — size filter only
        for record in SeqIO.parse(fasta_path, "fasta"):
            seq = str(record.seq).rstrip("*")
            if min_aa <= len(seq) <= max_aa:
                results.append((record.id, seq))

    logger.info(f"scan_direct_orfs: {len(results)} sequences from {fasta_path.name}")
    return results


def merge_smorf_results(pass1_seqs: list[tuple[str, str]],
                        pass2_seqs: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Union of Pass-1 and Pass-2 sequences, deduplicated by exact sequence.

    Pass-2 sequences that are novel get a '_p2' suffix on their ID.

    Args:
        pass1_seqs: List of (id, sequence) from Pyrodigal Pass-1.
        pass2_seqs: List of (id, sequence) from 6-frame Pass-2.

    Returns:
        Merged list of (id, sequence) tuples — Pass-1 first, then novel Pass-2.
    """
    merged: list[tuple[str, str]] = list(pass1_seqs)
    seen_seqs = {seq for _, seq in pass1_seqs}

    for seq_id, seq in pass2_seqs:
        if seq not in seen_seqs:
            seen_seqs.add(seq)
            merged.append((f"{seq_id}_p2", seq))

    logger.info(
        f"merge_smorf_results: {len(pass1_seqs)} pass1 + "
        f"{len(merged) - len(pass1_seqs)} novel pass2 = {len(merged)} total"
    )
    return merged
