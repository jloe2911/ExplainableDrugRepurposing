import unittest
from pathlib import Path
from unittest.mock import patch

from src.vocabulary import (
    load_drkg_entity_names,
    load_drkg_relation_metadata,
    short_entity_name,
)


class DrkgVocabularyTests(unittest.TestCase):
    def test_loads_all_supported_vocabulary_sources(self):
        rows_by_file = {
            "HETIONET_vocabulary.tsv": [
                {
                    "id": "Biological Process::GO:0055114",
                    "name": "oxidation-reduction process",
                    "kind": "Biological Process",
                }
            ],
            "DB_vocabulary.csv": [
                {"DrugBank ID": "DB00656", "Common name": "Trazodone"}
            ],
            "MESH_vocabulary.tsv": [{"d": "mesh:D000544", "name": "Alzheimer Disease"}],
            "NCBIGENE_vocabulary.tsv": [
                {
                    "ncbi": "http://bio2rdf.org/ncbigene:3356",
                    "label": (
                        "5-HT receptor (symbol:HTR2A, taxon:9606) [ncbigene:3356]"
                    ),
                }
            ],
            "relation_glossary.tsv": [
                {
                    "Relation-name": "DRUGBANK::target::Compound:Gene",
                    "Data-source": "DRUGBANK",
                    "Interaction-type": "target",
                    "Description": "The compound interacts with the gene.",
                }
            ],
        }

        def fake_read_rows(path, delimiter):
            del delimiter
            return rows_by_file.get(path.name, [])

        with patch("src.vocabulary._read_rows", side_effect=fake_read_rows):
            names = load_drkg_entity_names(Path("unused"))
            relations = load_drkg_relation_metadata(Path("unused"))

        self.assertEqual(names["Compound::DB00656"], "Trazodone")
        self.assertEqual(names["Disease::MESH:D000544"], "Alzheimer Disease")
        self.assertEqual(
            names["Biological Process::GO:0055114"],
            "oxidation-reduction process",
        )
        self.assertIn("symbol:HTR2A", names["Gene::3356"])
        self.assertEqual(
            relations["DRUGBANK::target::Compound:Gene"]["name"],
            "target",
        )
        self.assertEqual(short_entity_name("Gene::3356", names), "HTR2A")


if __name__ == "__main__":
    unittest.main()
