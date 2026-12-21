"""Regression tests for locus-scoped evidence grouping and exact GTF/GFF3 attribute parsing."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import scansion


def _build_two_contig_fixture(tmp_path: Path):
    rng = np.random.default_rng(123)
    codons = ["GCT", "GAA", "CTG", "AAA", "GGT", "ATC", "CCG", "CGT", "TTC", "GAC"]
    contigs, coords = {}, {}
    for name in ("c1", "c2"):
        parts, c_coords = ["ATATAT" * 60], []
        cur = len(parts[0])
        for _ in range(30):
            ex1 = "ATG" + "".join(rng.choice(codons, size=110)) + "CAG"
            intr = "GTAAGT" + ("TTAT" * 16) + "TTTTTTTCAG"
            ex2 = "".join(rng.choice(codons, size=110)) + "TAA"
            c_coords.append((cur + 1, cur + len(ex1), cur + len(ex1) + len(intr) + 1, cur + len(ex1) + len(intr) + len(ex2)))
            sp = "ATATTTAT" * 40
            parts.append(ex1 + intr + ex2 + sp)
            cur += len(ex1) + len(intr) + len(ex2) + len(sp)
        contigs[name], coords[name] = "".join(parts), c_coords
    fa_fwd, fa_rev = tmp_path / "two_fwd.fa", tmp_path / "two_rev.fa"
    fa_fwd.write_text("".join(f">{k}\n{contigs[k]}\n" for k in ("c1", "c2")), encoding="utf-8")
    fa_rev.write_text("".join(f">{k}\n{contigs[k]}\n" for k in ("c2", "c1")), encoding="utf-8")
    return fa_fwd, fa_rev, coords


def _genes(res) -> set[tuple[str, str, tuple[tuple[int, int], ...]]]:
    return {(g.chrom, g.strand, tuple(g.exons)) for g in res.genes}


def _write_rows(path: Path, rows: list[str]) -> Path:
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def test_rna_gtf_shared_tid_across_contigs_and_attr_boundaries(tmp_path: Path):
    fa_fwd, fa_rev, coords = _build_two_contig_fixture(tmp_path)
    unique, shared, decoy = [], [], []
    for c in ("c1", "c2"):
        for i, (gs, d1, a2, ge) in enumerate(coords[c]):
            for dst, attr in (
                (unique, f'transcript_id "{c}_t{i}"; cov "25.0";'),
                (shared, f'transcript_id "t{i}"; cov "25.0";'),
                (decoy, f'ref_transcript_id "x"; transcript_id "t{i}"; mean_cov "1.0"; cov "25.0";'),
            ):
                dst.extend((f"{c}\tWEFT\texon\t{gs}\t{d1}\t.\t+\t.\t{attr}", f"{c}\tWEFT\texon\t{a2}\t{ge}\t.\t+\t.\t{attr}"))
    p_u, p_s, p_d = _write_rows(tmp_path / "u.gtf", unique), _write_rows(tmp_path / "s.gtf", shared), _write_rows(tmp_path / "d.gtf", decoy)
    gu = _genes(scansion.annotate(fa_fwd, rna=p_u, threads=4))
    assert gu != _genes(scansion.annotate(fa_fwd, threads=4))
    assert _genes(scansion.annotate(fa_fwd, rna=p_s, threads=4)) == gu
    assert _genes(scansion.annotate(fa_rev, rna=p_s, threads=4)) == gu
    assert _genes(scansion.annotate(fa_fwd, rna=p_d, threads=4)) == gu


def test_protein_gff3_shared_parent_across_contigs_and_attr_boundaries(tmp_path: Path):
    fa_fwd, fa_rev, coords = _build_two_contig_fixture(tmp_path)
    unique, shared, decoy = [], [], []
    for c in ("c1", "c2"):
        for i, (gs, d1, a2, ge) in enumerate(coords[c][:20]):
            for dst, attr in (
                (unique, f"Parent={c}_P{i};Identity=0.95"),
                (shared, f"Parent=P{i};Identity=0.95"),
                (decoy, f"OrigParent=x;Parent=P{i};TargetIdentity=0.20;Identity=0.95"),
            ):
                dst.extend((f"{c}\tPROT\tCDS\t{gs}\t{d1}\t.\t+\t0\t{attr}", f"{c}\tPROT\tCDS\t{a2}\t{ge}\t.\t+\t0\t{attr}"))
    p_u, p_s, p_d = _write_rows(tmp_path / "u.gff3", unique), _write_rows(tmp_path / "s.gff3", shared), _write_rows(tmp_path / "d.gff3", decoy)
    gu = _genes(scansion.annotate(fa_fwd, proteins=p_u, threads=4))
    assert gu != _genes(scansion.annotate(fa_fwd, threads=4))
    assert _genes(scansion.annotate(fa_fwd, proteins=p_s, threads=4)) == gu
    assert _genes(scansion.annotate(fa_rev, proteins=p_s, threads=4)) == gu
    assert _genes(scansion.annotate(fa_fwd, proteins=p_d, threads=4)) == gu
