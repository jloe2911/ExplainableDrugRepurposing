# Chapter 6 GNBR semantic-leakage audit

Audit date: 2026-12-07
Scope: corrected seed-0 validation/test endpoints; read-only analysis; no training or checkpoint modification.

## Executive conclusion

`GNBR::T::Compound:Disease` is not a generic association. It is the GNBR chemical-disease theme **treatment/therapy (including investigatory)**. In DRKG it is a directed `Compound -> Disease` predicate. It is therefore a direct semantic equivalent of the Chapter 6 target claim `DRUGBANK::treats::Compound:Disease`, although GNBR's underlying evidence is text-mined and may describe investigational rather than established therapy.

The previously reported count needs one correction: 479 is the combined held-out overlap, comprising **142 validation and 337 test pairs**, not 479 test pairs. All 479 GNBR-T triples are class A semantic equivalents. Leaving them and their generated reverse edges in the encoder would leak the answer for validation checkpoint selection and final testing.

The experiment is **not ready for the seed-0 pilot** until the corrected graph builder removes `GNBR::T` forward and generated reverse edges for every validation and test endpoint pair, adds assertions/tests for this semantic exclusion, increments the protocol identifier, reruns preflight, and commits the resulting code in a clean revision.

## Evidence and semantics

DRKG defines `drkg.tsv` as `(head, relation, tail)` triples and supplies `relation_glossary.tsv` as the relation/source glossary. It combines 5,874,261 triples and 107 edge types, including 77,782 GNBR compound-disease triples. [Official DRKG repository](https://github.com/gnn4dr/DRKG)

The local glossary states:

| Canonical DRKG relation | Source | Direction | Gloss |
|---|---|---|---|
| `DRUGBANK::treats::Compound:Disease` | DrugBank | Compound -> Disease | compound treats disease |
| `GNBR::T::Compound:Disease` | GNBR | Compound -> Disease | treatment/therapy, including investigatory |

The original GNBR paper independently defines chemical-disease theme `T` as “Treatment/therapy (incl. investigatory).” [Percha and Altman, Bioinformatics](https://academic.oup.com/bioinformatics/article/34/15/2614/4911883) The GNBR dataset description says its labeled weighted networks derive from single sentences in PubMed abstracts; dependency paths are assigned theme scores, with manually reviewed flagship paths. It lists `T` under chemical-disease themes with the same treatment/therapy meaning. [GNBR dataset and format](https://zenodo.org/records/3346007)

Thus `T` means an asserted therapeutic relationship, potentially investigational. “Investigatory” lowers certainty/clinical maturity; it does not change the predicate into a broad non-therapeutic association. The target and GNBR-T claims have the same head/tail direction and the same link-prediction meaning.

### Evidence boundary

The local DRKG triple retains only canonical endpoints, predicate, and source encoded in the relation name. It does **not** retain GNBR PMID, sentence number/text, dependency path, theme score, flagship-path flag, or confidence. GNBR provides such information in its separate 408.8 MB compressed chemical-disease sentence/path release, but DRKG does not provide a reversible pair-to-sentence mapping here. Accordingly:

- semantic equivalence is verified at the predicate level;
- the factual correctness or clinical status of each text-mined pair is not independently verified;
- no pair was reclassified from `T` based on imagined sentence evidence.

## The 479 GNBR-T overlaps

`CHAPTER6_GNBR_OVERLAPS.csv` contains one row per held-out GNBR-T overlap with canonical identifiers, preferred labels, partition, target and GNBR triples, generated reverse triple, additional same-endpoint predicates, classification, source, and evidence limitation.

All 479 are category **A: direct semantic equivalent** because their explicit predicate is treatment/therapy. None are category B or C at the relation-semantic level. This does not claim that all 479 therapies are clinically established or that GNBR extracted every sentence correctly.

Examples:

| Partition | Compound | Disease | Classification |
|---|---|---|---|
| test | Leuprolide (`DB00007`) | Leiomyoma (`D007889`) | A: GNBR-T explicitly encodes treatment/therapy |
| test | Goserelin (`DB00014`) | Breast Neoplasms (`D001943`) | A |
| validation | Goserelin (`DB00014`) | Endometriosis (`D004715`) | A |
| test | Desmopressin (`DB00035`) | Nocturia (`D053158`) | A |
| test | Oprelvekin (`DB00038`) | Thrombocytopenia (`D013921`) | A |

No B/C examples exist within the GNBR-T subset. Examples of B and C occur in the broader same-endpoint audit below.

### Reverse edges

Raw `drkg.tsv` contains the forward GNBR-T triple and no explicit reverse triple. The corrected graph construction generates `('Disease', 'rev_GNBR::T::Compound:Disease', 'Compound')`. Both forms carry the same fact into message passing and both must be excluded for relevant validation/test pairs.

## Other same-endpoint predicates

Every retained compound-disease relation type was checked against the combined 1,391 validation/test endpoint pairs. Only four non-target types overlapped:

| Relation | Pairs | Classification | Reason |
|---|---:|---|---|
| `GNBR::T` | 479 | A: genuine target leakage | Explicit treatment/therapy predicate |
| `GNBR::C` | 1 | C: ambiguous | “Inhibits cell growth,” especially cancers, may be therapeutic evidence but is not itself an explicit treatment assertion; pair-level sentence evidence is absent |
| `GNBR::J` | 1 | B: legitimate context | Role in disease pathogenesis, not treatment |
| `GNBR::Sa` | 2 | B: legitimate context | Side effect/adverse event, not treatment |

Concrete B examples are Betamethasone–Congenital Adrenal Hyperplasia and Dopamine–Cardiac Arrhythmias under `Sa`, and Iron–Neuroaxonal Dystrophies under `J`. The C example is Prednisolone phosphate–Neoplasms under `C`.

The remaining compound-disease predicates—`GNBR::Pa` (alleviates/reduces), `GNBR::Pr` (prevents/suppresses), `GNBR::Mp` (progression biomarker), Hetionet `CtD` (treats), and Hetionet `CpD` (palliates)—had **zero exact held-out endpoint overlaps** in this split. `Pa`, `Pr`, and Hetionet `CtD` are treatment-like and should remain on a permanent semantic-leakage assertion list even though they currently remove no edges.

## Protocol comparison

The encoder has 10,949,638 directed edges after generated reverses. Exact counts are in `CHAPTER6_GNBR_PROTOCOL_COMPARISON.csv`.

| Protocol | Validation/test pairs removed | Forward + reverse edges removed | Remaining edges | Assessment |
|---|---:|---:|---:|---|
| Retain all GNBR | 0 / 0 | 0 | 10,949,638 | Invalid: 142 validation and 337 test answers remain exposed |
| Remove verified semantic equivalents | 142 / 337 | 479 + 479 = 958 | 10,948,680 | Recommended primary protocol |
| Remove all held-out GNBR-T | 142 / 337 | 958 | 10,948,680 | Numerically identical sensitivity protocol because every overlap is class A |

Removing test GNBR-T edges alone is insufficient: validation GNBR-T edges would still bias epoch and architecture selection. Exclusion must be partition-aware and applied before generating reverse edges, or applied symmetrically to both canonical directions with endpoint assertions afterward.

## Recommendation

Primary protocol:

1. Define a semantic target-equivalence denylist containing at minimum `GNBR::T` and Hetionet `CtD`.
2. Before reverse-edge construction, remove denylisted edges whose canonical endpoints belong to validation or test.
3. Generate reverse edges only from the already-filtered relation sets.
4. Assert zero validation/test endpoint overlap for every denylisted forward and reverse canonical edge type.
5. Continue retaining `GNBR::J` and `GNBR::Sa` as legitimate non-answer context.
6. Retain `GNBR::C` provisionally but report it as uncertain; run a declared sensitivity analysis removing its single held-out overlap if desired.
7. Keep `Pa`, `Pr`, `CpD`, and other treatment-like predicates in automated overlap reporting even when their current overlap is zero.

This distinguishes genuine target leakage (GNBR-T), legitimate relational context (J/Sa), and uncertainty (C). The primary and conservative GNBR-T protocols coincide for this split, so there is no reason to expose GNBR-T in the primary experiment.
