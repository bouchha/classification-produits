"""Prétraitement du texte (module B2).

- décodage des entités HTML (parfois encodées deux fois), suppression des balises et des URL
- normalisation Unicode (NFC) et des espaces
- texte final = titre + description ; description vide ou recopiant le titre -> titre seul
"""
import html
import re
import unicodedata


def clean_text(s):
    if not isinstance(s, str) or not s.strip():
        return ""
    s = html.unescape(html.unescape(s))           # &eacute; -> é
    s = re.sub(r"<[^>]+>", " ", s)                # balises <p>, <br />...
    s = re.sub(r"(https?://|www\.)\S+", " ", s)   # URL
    s = unicodedata.normalize("NFC", s)
    return re.sub(r"\s+", " ", s).strip()


def build_text(designation, description):
    d = clean_text(designation)
    desc = clean_text(description)
    if not desc or desc.lower() in d.lower():
        return d
    return d + " . " + desc


def stats_texte(df):
    """Chiffres utilisés dans le rapport pour justifier le nettoyage."""
    desc = df["description"].fillna("").astype(str)
    n_mots = df["text"].str.split().str.len()
    return {"pct_description_vide": round((desc.str.strip() == "").mean() * 100, 1),
            "pct_description_html": round(desc.str.contains(r"<[^>]+>|&[a-z]+;", regex=True).mean() * 100, 1),
            "mots_mediane": int(n_mots.median()),
            "mots_p90": int(n_mots.quantile(0.9))}
