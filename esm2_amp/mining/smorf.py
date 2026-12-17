"""
smORF prediction using Pyrodigal.

ADR-003: Pyrodigal baseline + optional smORF validator
- Pass 1: Pyrodigal meta=True (broad sweep)
- Post-filter: 10-50 AA range (smORF range)
- Pass 2: smORF-specific validator (Phase 1.5, separate branch)
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import pyrodigal

logger = logging.getLogger(__name__)


@dataclass
class SmORF:
    """Small Open Reading Frame."""
    contig_id: str
    start: int
    end: int
    strand: int
    sequence: str
    length_aa: int
    score: float
    metadata: dict = None

    def __post_init__(self):
        """Initialize derived fields."""
        if self.length_aa == 0:
            self.length_aa = len(self.sequence)
        if self.metadata is None:
            self.metadata = {}


class SmORFPredictor:
    """
    smORF prediction using Pyrodigal.

    ADR-003: Pyrodigal Pass 1 (recall-limited baseline, explicitly documented)
    """

    def __init__(
        self,
        meta_mode: bool = True,
        min_gene_length: int = 90,  # Nucleotides (default Pyrodigal)
        filter_aa_min: int = 10,
        filter_aa_max: int = 50,
    ):
        """
        Initialize smORF predictor.

        Args:
            meta_mode: Use meta mode (True for metagenomic contigs)
            min_gene_length: Minimum gene length in nucleotides
            filter_aa_min: Post-filter minimum length in amino acids
            filter_aa_max: Post-filter maximum length in amino acids
        """
        self.meta_mode = meta_mode
        self.min_gene_length = min_gene_length
        self.filter_aa_min = filter_aa_min
        self.filter_aa_max = filter_aa_max

        logger.info(
            f"Initialized Pyrodigal: meta={meta_mode}, "
            f"min_gene={min_gene_length}nt, "
            f"filter={filter_aa_min}-{filter_aa_max} AA"
        )

        # Initialize gene finder
        self.gene_finder = pyrodigal.GeneFinder(
            meta=meta_mode,
            min_gene=min_gene_length,
        )

    def predict(
        self,
        contig_sequence: str,
        contig_id: str = "contig",
    ) -> List[SmORF]:
        """
        Predict smORFs in a single contig.

        Args:
            contig_sequence: DNA/RNA sequence
            contig_id: Contig identifier

        Returns:
            List of SmORF objects
        """
        # Find genes
        try:
            genes = self.gene_finder.find_genes(contig_sequence.encode())
        except Exception as e:
            logger.warning(f"Pyrodigal failed on {contig_id}: {e}")
            return []

        # Convert to SmORF objects and filter
        smorfs = []
        for gene in genes:
            aa_sequence = gene.translate()
            length_aa = len(aa_sequence)

            # Filter by length (smORF range)
            if self.filter_aa_min <= length_aa <= self.filter_aa_max:
                smorf = SmORF(
                    contig_id=contig_id,
                    start=gene.begin,
                    end=gene.end,
                    strand=gene.strand,
                    sequence=aa_sequence,
                    length_aa=length_aa,
                    score=gene.score,
                    metadata={
                        'partial_gene': gene.partial_gene,
                        'rbs_motif': gene.rbs_motif,
                    },
                )
                smorfs.append(smorf)

        return smorfs

    def predict_batch(
        self,
        contigs: dict,  # {contig_id: sequence}
        show_progress: bool = True,
    ) -> List[SmORF]:
        """
        Predict smORFs in multiple contigs.

        Args:
            contigs: Dictionary mapping contig IDs to sequences
            show_progress: Show progress bar

        Returns:
            List of all SmORF objects
        """
        all_smorfs = []

        iterator = contigs.items()
        if show_progress:
            from tqdm import tqdm
            iterator = tqdm(iterator, desc="Predicting smORFs", total=len(contigs))

        for contig_id, sequence in iterator:
            smorfs = self.predict(sequence, contig_id)
            all_smorfs.extend(smorfs)

        logger.info(f"Predicted {len(all_smorfs)} smORFs from {len(contigs)} contigs")
        return all_smorfs

    def predict_from_fasta(
        self,
        fasta_path: Path,
        max_contigs: Optional[int] = None,
    ) -> List[SmORF]:
        """
        Predict smORFs from FASTA file.

        Args:
            fasta_path: Path to FASTA file with contigs
            max_contigs: Maximum number of contigs to process (for testing)

        Returns:
            List of SmORF objects
        """
        from Bio import SeqIO

        contigs = {}
        for i, record in enumerate(SeqIO.parse(fasta_path, "fasta")):
            if max_contigs and i >= max_contigs:
                break
            contigs[record.id] = str(record.seq)

        logger.info(f"Loaded {len(contigs)} contigs from {fasta_path}")
        return self.predict_batch(contigs)

    def to_fasta(self, smorfs: List[SmORF], output_path: Path) -> None:
        """
        Write smORFs to FASTA file.

        Args:
            smorfs: List of SmORF objects
            output_path: Output FASTA path
        """
        from Bio.Seq import Seq
        from Bio.SeqRecord import SeqRecord
        from Bio import SeqIO

        output_path.parent.mkdir(parents=True, exist_ok=True)

        records = []
        for i, smorf in enumerate(smorfs):
            record = SeqRecord(
                Seq(smorf.sequence),
                id=f"smORF_{i}",
                description=f"{smorf.contig_id}:{smorf.start}-{smorf.end}({smorf.strand}) len={smorf.length_aa}",
            )
            records.append(record)

        SeqIO.write(records, output_path, "fasta")
        logger.info(f"Wrote {len(records)} smORFs to {output_path}")


class SmORFValidator:
    """
    smORF-specific validator (Pass 2, Phase 1.5).

    This is a separate, benchmarkable branch for improved recall
    on short ORFs that Pyrodigal might miss.

    NOT IMPLEMENTED IN MVP - placeholder for Phase 1.5.
    """

    def __init__(self):
        """Initialize validator."""
        logger.warning("SmORFValidator is a Phase 1.5 feature - not implemented in MVP")

    def validate(self, smorfs: List[SmORF]) -> List[SmORF]:
        """
        Validate smORFs with additional criteria.

        Phase 1.5: Implement short-ORF specific validation:
        - RBS motif scoring
        - Codon usage bias
        - Minimum ORF length without ATG requirement

        Args:
            smorfs: List of candidate smORFs

        Returns:
            Validated smORFs
        """
        raise NotImplementedError("Phase 1.5 feature")


def predict_smorfs(
    fasta_path: Path,
    config: dict,
    output_fasta: Optional[Path] = None,
) -> List[SmORF]:
    """
    Convenience function to predict smORFs from configuration.

    Args:
        fasta_path: Path to contig FASTA
        config: smORF configuration dict
        output_fasta: Optional output FASTA path

    Returns:
        List of SmORF objects
    """
    predictor = SmORFPredictor(
        meta_mode=config.get('mode', 'meta') == 'meta',
        min_gene_length=config.get('min_gene', 90),
        filter_aa_min=config.get('filter_aa_range', [10, 50])[0],
        filter_aa_max=config.get('filter_aa_range', [10, 50])[1],
    )

    smorfs = predictor.predict_from_fasta(fasta_path)

    if output_fasta:
        predictor.to_fasta(smorfs, output_fasta)

    return smorfs
