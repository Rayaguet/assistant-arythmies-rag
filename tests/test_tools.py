"""Tests unitaires des outils déterministes : python -m unittest tests.test_tools"""
import os
import tempfile
import unittest
from pathlib import Path

from src import tools


class TestTools(unittest.TestCase):
    def test_cha2ds2_vasc_cas_du_jeu_de_test(self):
        c = tools.calculer_cha2ds2_vasc
        self.assertEqual(c(76, "M", hypertension=True, diabete=True), 4)            # M01
        self.assertEqual(c(68, "F", hypertension=True, avc_ait=True), 5)            # M02
        self.assertEqual(c(55, "M", insuffisance_cardiaque=True), 1)                # M03
        self.assertEqual(c(80, "F", diabete=True, maladie_vasculaire=True, avc_ait=True), 7)  # M04
        self.assertEqual(c(62, "M"), 0)                                             # M05
        self.assertEqual(c(72, "F", hypertension=True), 3)                          # M10

    def test_cha2ds2_vasc_bornes_age(self):
        c = tools.calculer_cha2ds2_vasc
        self.assertEqual(c(64, "M"), 0)
        self.assertEqual(c(65, "M"), 1)
        self.assertEqual(c(74, "M"), 1)
        self.assertEqual(c(75, "M"), 2)
        self.assertEqual(c(90, "F", True, True, True, True, True), 9)  # score maximal

    def test_frequence(self):
        f = tools.classer_frequence_cardiaque
        self.assertEqual(f(52), "bradycardie")
        self.assertEqual(f(60), "normale")
        self.assertEqual(f(100), "normale")
        self.assertEqual(f(101), "tachycardie")
        with self.assertRaises(ValueError):
            f(0)

    def test_noter_symptome_ecrit_une_ligne(self):
        with tempfile.TemporaryDirectory() as d:
            tools.JOURNAL = Path(d) / "j.jsonl"
            tools.noter_symptome("palpitations", "hier 22 h", 10, "café")
            self.assertEqual(len(tools.JOURNAL.read_text(encoding="utf-8").splitlines()), 1)


if __name__ == "__main__":
    unittest.main()
