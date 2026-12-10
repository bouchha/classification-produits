from src.nlp.preprocess import build_text, clean_text
from src.utils import mcnemar
import numpy as np


def test_html_et_entites():
    assert clean_text("Taille de l&#39;&eacute;cran<br />OK") == "Taille de l'écran OK"


def test_entites_doublement_encodees():
    assert clean_text("id&amp;eacute;es") == "idées"


def test_url_supprimee():
    assert clean_text("voir https://exemple.com ici") == "voir ici"


def test_description_vide():
    assert build_text("Figurine Pop", None) == "Figurine Pop"


def test_description_recopiant_le_titre():
    assert build_text("Lampe LED", "<b>lampe led</b>") == "Lampe LED"


def test_titre_en_tete():
    assert build_text("Lampe LED", "Éclairage puissant") == "Lampe LED . Éclairage puissant"


def test_mcnemar_symetrique():
    a = np.array([True, False, True, False])
    res = mcnemar(a, ~a)
    assert res["A_juste_B_faux"] == 2 and res["A_faux_B_juste"] == 2
