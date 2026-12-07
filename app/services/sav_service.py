"""Le mode SAV : un artisan poseur déclare un SAV, LIA remplit la fiche en parlant avec lui.

Le modèle parle ; le code tient la fiche. Ce qui est obligatoire, l'ordre des questions, ce qui
manque, la priorité, le service et la garantie sont calculés ici, jamais par le modèle. Le modèle
extrait ce que dit l'artisan et l'écrit dans la fiche par l'outil ``noter`` ; chaque valeur passe
par la validation Pydantic avant d'entrer, et sa raison revient au modèle si elle est refusée.

Le même tour sert le chat écrit et le vocal : ``SavTurn.run()`` rend des événements SSE du même
format que ``WikiAnswer`` (``message``, ``reset``, ``sources``), plus ``fiche`` (l'état de la fiche
après chaque ``noter``) et ``recapitulatif`` (la carte, construite par le serveur).

L'état de la fiche est porté par le ``metadata_json`` du dernier message de l'assistant
(``{"sav": état}``) : pas de table pour la démonstration.
"""
from __future__ import annotations

import json
import logging
import re
import time
import unicodedata
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Dict, List, Literal, Optional, Sequence, Tuple

from pydantic import BaseModel, TypeAdapter, ValidationError
from sqlmodel import Session, select

from app.config import settings
from app.models.message import Message
from app.services.mistral_service import chat_stream

logger = logging.getLogger(__name__)

PROMPTS = Path(__file__).resolve().parent.parent / "prompts"
MAX_APPELS = 5
RELANCES_MAX = 2

# ---------------------------------------------------------------------------
# Le formulaire
# ---------------------------------------------------------------------------

NATURES = {
    "transport": "Casse ou dommage au transport",
    "non_conforme": "Non-conformité de commande",
    "manquant": "Pièce manquante",
    "fonctionnement": "Fonctionnement, quincaillerie",
    "etancheite": "Étanchéité eau ou air",
    "vitrage": "Vitrage",
    "aspect": "Aspect, surface",
    "motorisation": "Motorisation, volet roulant",
    "autre": "Autre",
}
TYPES_ELEMENT = {
    "fenetre": "Fenêtre", "porte_fenetre": "Porte-fenêtre", "coulissant": "Coulissant",
    "porte_entree": "Porte d'entrée", "volet_roulant": "Volet roulant", "bso": "BSO",
    "moustiquaire": "Moustiquaire", "fixe": "Fixe", "autre": "Autre",
}
OUVERTURES = {"battant": "Battant", "oscillo_battant": "Oscillo-battant", "soufflet": "Soufflet",
              "coulissant": "Coulissant", "galandage": "Galandage"}
MOMENTS = {"livraison": "À la livraison", "stockage": "Au stockage", "pose": "À la pose",
           "apres_mise_en_service": "Après la mise en service"}
ETATS_POSE = {"non_pose": "Non posé", "en_cours": "Pose en cours", "pose": "Posé"}
ATTENDUS = {"piece": "Envoi d'une pièce", "intervention": "Intervention sur chantier",
            "remplacement": "Remplacement", "conseil": "Conseil technique", "avoir": "Avoir"}
FACES = {"interieure": "Face intérieure", "exterieure": "Face extérieure"}
POSITIONS = {"haut": "Haut", "bas": "Bas", "gauche": "Gauche", "droite": "Droite",
             "poignee": "Poignée", "partout": "Partout"}
LOCALISATIONS = {"bas": "Bas de la menuiserie", "angle": "Angle", "jonction_maconnerie": "Jonction avec la maçonnerie",
                 "entre_ouvrants": "Entre ouvrants", "autre": "Autre"}
CONDITIONS = {"pluie_battante": "Pluie battante", "vent": "Vent", "toujours": "Toujours"}
CONSTATS_VITRAGE = {"casse": "Casse", "rayure": "Rayure", "buee_entre_verres": "Buée entre les verres",
                    "condensation_ext": "Condensation extérieure", "condensation_int": "Condensation intérieure"}
PANNES_MOTO = {"ne_repond_pas": "Ne répond pas", "s_arrete": "S'arrête en cours de route",
               "bruit": "Bruit anormal", "commande": "Problème de commande"}


def _date_iso(valeur: str) -> str:
    """AAAA-MM-JJ, ou AAAA-MM (date approximative), pas dans le futur."""
    v = str(valeur).strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", v):
        d = date.fromisoformat(v)
    elif re.fullmatch(r"\d{4}-\d{2}", v):
        d = date.fromisoformat(v + "-01")
    else:
        raise ValueError("date attendue au format AAAA-MM-JJ (ou AAAA-MM si elle est approximative)")
    if d > date.today():
        raise ValueError("cette date est dans le futur")
    if d.year < 2000:
        raise ValueError("date trop ancienne")
    return v


def _telephone(valeur: str) -> str:
    chiffres = re.sub(r"\D", "", str(valeur))
    if chiffres.startswith("33") and len(chiffres) == 11:
        chiffres = "0" + chiffres[2:]
    if not re.fullmatch(r"0[1-9]\d{8}", chiffres):
        raise ValueError("un numéro français a 10 chiffres et commence par 0")
    return " ".join(chiffres[i:i + 2] for i in range(0, 10, 2))


def _code_postal(valeur: str) -> str:
    v = re.sub(r"\s", "", str(valeur))
    if not re.fullmatch(r"\d{5}", v):
        raise ValueError("un code postal a 5 chiffres")
    return v


def _email(valeur: str) -> str:
    v = str(valeur).strip().lower()
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]{2,}", v):
        raise ValueError("adresse e-mail invalide")
    return v


def _texte(valeur: Any) -> str:
    v = str(valeur).strip()
    if len(v) < 2:
        raise ValueError("valeur trop courte")
    if len(v) > 600:
        raise ValueError("valeur trop longue (600 caractères au plus)")
    return v


def _bool(valeur: Any) -> bool:
    if isinstance(valeur, bool):
        return valeur
    v = _norm(str(valeur))
    if v in ("oui", "true", "vrai", "1"):
        return True
    if v in ("non", "false", "faux", "0"):
        return False
    raise ValueError("oui ou non attendu")


def _norm(texte: str) -> str:
    t = unicodedata.normalize("NFD", texte or "")
    return "".join(c for c in t if unicodedata.category(c) != "Mn").lower().strip()


def _quantite(valeur: Any) -> int:
    n = int(str(valeur).strip())
    if not 1 <= n <= 99:
        raise ValueError("quantité entre 1 et 99")
    return n


@dataclass
class Champ:
    """Un champ de la fiche. ``niveau`` : O obligatoire, C conditionnel (obligatoire quand
    ``actif`` est vrai), F facultatif. ``inconnu`` : l'artisan peut dire qu'il ne sait pas."""
    cle: str
    groupe: str
    libelle: str
    niveau: str
    question: str
    choix: Optional[Dict[str, str]] = None
    valide: Optional[Callable[[Any], Any]] = None
    actif: Callable[[Dict[str, Any]], bool] = lambda v: True
    inconnu: bool = False
    repli: str = ""
    aide: str = ""


def _nat(*natures: str) -> Callable[[Dict[str, Any]], bool]:
    return lambda v: v.get("nature") in natures


def _posee(v: Dict[str, Any]) -> bool:
    return v.get("etat_pose") == "pose"


CHAMPS: List[Champ] = [
    # --- constat d'abord : l'artisan commence par raconter ce qui se passe ---
    Champ("nature", "Constat", "Nature du problème", "O", "Qu'est-ce qui ne va pas exactement ?", choix=NATURES,
          aide="une des natures de la liste"),
    Champ("description", "Constat", "Description", "O", "Pouvez-vous me décrire le problème avec vos mots ?",
          valide=_texte, aide="les mots de l'artisan, gardés tels quels"),
    Champ("ferme_et_securise", "Constat", "Ferme et logement sécurisé", "O",
          "La menuiserie ferme-t-elle encore, et le logement est-il hors d'eau et sécurisé ?", valide=_bool,
          aide="false = urgence"),
    Champ("moment_decouverte", "Constat", "Découvert", "O", "Quand l'avez-vous constaté : à la livraison, à la pose, ou après ?",
          choix=MOMENTS),
    # branches du constat
    Champ("reserves_bordereau", "Constat", "Réserves sur le bordereau", "C",
          "Avez-vous porté des réserves sur le bordereau du transporteur ?", valide=_bool, actif=_nat("transport")),
    Champ("reserves_confirmees", "Constat", "Réserves confirmées par écrit", "C",
          "Ces réserves ont-elles été confirmées par écrit au transporteur ?", valide=_bool,
          actif=lambda v: v.get("nature") == "transport" and v.get("reserves_bordereau") is True),
    Champ("commande_attendu", "Constat", "Ce qui était commandé", "C", "Qu'est-ce qui était commandé ?",
          valide=_texte, actif=_nat("non_conforme")),
    Champ("recu", "Constat", "Ce qui a été reçu", "C", "Et qu'est-ce qui a été reçu ?", valide=_texte,
          actif=_nat("non_conforme")),
    Champ("piece_manquante", "Constat", "Pièce manquante", "C", "Quelle pièce manque ?", valide=_texte,
          actif=_nat("manquant")),
    Champ("quantite_manquante", "Constat", "Quantité manquante", "C", "Combien en manque-t-il ?", valide=_quantite,
          actif=_nat("manquant")),
    Champ("symptome", "Constat", "Symptôme", "C", "Que fait-elle exactement : elle frotte, elle ferme dur, la poignée est bloquée ?",
          valide=_texte, actif=_nat("fonctionnement")),
    Champ("position", "Constat", "Position du défaut", "C", "Où cela se produit-il : en haut, en bas, côté poignée ?",
          choix=POSITIONS, actif=_nat("fonctionnement")),
    Champ("localisation_fuite", "Constat", "Où ça passe", "C", "Où passe l'eau ou l'air : en bas, dans un angle, à la jonction avec la maçonnerie ?",
          choix=LOCALISATIONS, actif=_nat("etancheite")),
    Champ("conditions_fuite", "Constat", "Dans quelles conditions", "C", "Dans quelles conditions : pluie battante, vent, ou tout le temps ?",
          choix=CONDITIONS, actif=_nat("etancheite")),
    Champ("constat_vitrage", "Constat", "Constat sur le vitrage", "C", "Que constatez-vous sur le vitrage : casse, rayure, buée entre les verres ?",
          choix=CONSTATS_VITRAGE, actif=_nat("vitrage")),
    Champ("face", "Constat", "Face concernée", "C", "Sur quelle face : intérieure ou extérieure ?", choix=FACES,
          actif=_nat("vitrage", "aspect")),
    Champ("defaut_aspect", "Constat", "Défaut d'aspect", "C", "Quel est le défaut : rayure, laquage, plaxage, teinte ?",
          valide=_texte, actif=_nat("aspect")),
    Champ("panne_motorisation", "Constat", "Ce qui ne marche pas", "C", "Que fait le volet : il ne répond plus, il s'arrête, il fait du bruit ?",
          choix=PANNES_MOTO, actif=_nat("motorisation")),
    Champ("alimentation_verifiee", "Constat", "Alimentation vérifiée", "C", "L'alimentation électrique est-elle vérifiée ?",
          valide=_bool, actif=_nat("motorisation")),
    Champ("deja_tente", "Constat", "Déjà tenté", "C", "Avez-vous déjà essayé quelque chose, un réglage par exemple ?",
          valide=_texte, actif=_nat("fonctionnement", "etancheite", "motorisation"), inconnu=True),
    # --- élément concerné ---
    Champ("emplacement", "Élément concerné", "Emplacement", "O", "Où se trouve-t-elle : quelle pièce, quel repère ?", valide=_texte),
    Champ("type_element", "Élément concerné", "Type", "O", "C'est une fenêtre, une porte-fenêtre, un coulissant, un volet… ?", choix=TYPES_ELEMENT),
    Champ("ouverture", "Élément concerné", "Ouverture", "C", "Elle s'ouvre comment : battant, oscillo-battant, soufflet ?", choix=OUVERTURES,
          actif=lambda v: v.get("type_element") in ("fenetre", "porte_fenetre"), inconnu=True),
    Champ("dimensions", "Élément concerné", "Dimensions", "C", "Quelles sont les dimensions, largeur par hauteur ?", valide=_texte,
          actif=_nat("non_conforme"), inconnu=True),
    Champ("coloris", "Élément concerné", "Coloris", "C", "Quel est le coloris, commandé et reçu ?", valide=_texte,
          actif=_nat("non_conforme", "aspect"), inconnu=True),
    Champ("gamme", "Élément concerné", "Gamme", "F", "Connaissez-vous la gamme (PERFORM, LUMINE65, SOLEAL…) ?", valide=_texte, inconnu=True),
    # --- chantier ---
    Champ("client_final", "Chantier", "Client final / chantier", "O", "Chez qui est le chantier ?", valide=_texte),
    Champ("adresse_rue", "Chantier", "Adresse de pose", "O", "Quelle est l'adresse du chantier, numéro et rue ?", valide=_texte),
    Champ("code_postal", "Chantier", "Code postal", "O", "Et le code postal ?", valide=_code_postal),
    Champ("ville", "Chantier", "Ville", "O", "Dans quelle ville ?", valide=_texte),
    Champ("contact_sur_place", "Chantier", "Contact sur place", "F", "Y a-t-il un contact sur place, si ce n'est pas vous ?", valide=_texte),
    Champ("acces", "Chantier", "Accès", "F", "Des contraintes d'accès : étage, nacelle, échafaudage ?", valide=_texte),
    # --- commande ---
    Champ("numero_commande", "Commande", "N° de commande / AR / BL / facture", "O",
          "Avez-vous un numéro de commande, d'accusé de réception ou de bon de livraison ?", valide=_texte, inconnu=True,
          repli="À défaut, le nom du client final et la date de livraison suffisent au SAV, ou une photo de l'étiquette sur le châssis."),
    Champ("date_livraison", "Commande", "Date de livraison", "O", "À peu près quand la menuiserie a-t-elle été livrée ?", valide=_date_iso, inconnu=True),
    Champ("etat_pose", "Commande", "État de la pose", "O", "Est-elle posée, en cours de pose, ou pas encore posée ?", choix=ETATS_POSE),
    Champ("date_pose", "Commande", "Date de pose", "C", "Elle a été posée quand, à peu près ?", valide=_date_iso, actif=_posee, inconnu=True),
    Champ("photos", "Commande", "Photos", "C", "Avez-vous des photos à joindre ?", valide=_bool,
          actif=_nat("transport", "vitrage", "aspect", "non_conforme"),
          aide="oui = photos à joindre à la fiche"),
    # --- demandeur ---
    Champ("societe", "Demandeur", "Société", "O", "Quelle est votre société ?", valide=_texte),
    Champ("contact", "Demandeur", "Contact", "O", "À quel nom ?", valide=_texte),
    Champ("telephone", "Demandeur", "Téléphone de rappel", "O", "Quel numéro pour vous rappeler ?", valide=_telephone),
    Champ("email", "Demandeur", "E-mail", "F", "Une adresse e-mail pour la confirmation ?", valide=_email),
    # --- demande ---
    Champ("attendu", "Demande", "Ce que vous attendez", "O", "Qu'attendez-vous de nous : une pièce, une intervention, un remplacement, un conseil ?",
          choix=ATTENDUS),
    Champ("commentaire", "Demande", "Commentaire", "F", "Autre chose à ajouter ?", valide=_texte),
]
PAR_CLE: Dict[str, Champ] = {c.cle: c for c in CHAMPS}
ORDRE: Dict[str, int] = {c.cle: i for i, c in enumerate(CHAMPS)}
GROUPES_ORDRE = ["Demandeur", "Chantier", "Commande", "Élément concerné", "Constat", "Demande"]
# Si la menuiserie ne ferme pas ou n'est pas sécurisée : le rappel d'abord.
URGENCE_D_ABORD = ["telephone", "adresse_rue", "code_postal", "ville"]


def _adaptateur(champ: Champ) -> TypeAdapter:
    if champ.choix:
        return TypeAdapter(Literal[tuple(champ.choix)])  # type: ignore[valid-type]
    return TypeAdapter(Any)


def valider_champ(cle: str, valeur: Any) -> Tuple[Any, Optional[str]]:
    """(valeur normalisée, None) ou (None, raison du refus, dite au modèle)."""
    champ = PAR_CLE.get(cle)
    if champ is None:
        return None, f"champ inconnu : {cle}"
    try:
        if champ.choix:
            v = _norm(str(valeur)).replace(" ", "_").replace("-", "_")
            return _adaptateur(champ).validate_python(v), None
        return (champ.valide(valeur) if champ.valide else _texte(valeur)), None
    except ValidationError:
        return None, f"valeur hors liste pour {cle} : choisir parmi {', '.join(champ.choix or {})}"
    except (ValueError, TypeError) as exc:
        return None, f"{cle} refusé : {exc}"


# ---------------------------------------------------------------------------
# L'état de la fiche
# ---------------------------------------------------------------------------

def etat_neuf(utilisateur: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    etat: Dict[str, Any] = {
        "champs": {}, "relances": {}, "tour": 0, "recap_tour": None, "fac_tour": None, "numero": None,
    }
    if utilisateur:
        # Ce que le compte connaît est pré-rempli et soumis à confirmation au récapitulatif.
        if utilisateur.get("username"):
            etat["champs"]["contact"] = {"v": utilisateur["username"], "etat": "deduit"}
        if utilisateur.get("email"):
            etat["champs"]["email"] = {"v": utilisateur["email"], "etat": "deduit"}
    return etat


def valeurs(etat: Dict[str, Any]) -> Dict[str, Any]:
    return {k: c["v"] for k, c in etat["champs"].items() if c.get("etat") in ("dit", "deduit")}


def actifs(etat: Dict[str, Any]) -> List[Champ]:
    v = valeurs(etat)
    return [c for c in CHAMPS if c.actif(v)]


def _vide(etat: Dict[str, Any], cle: str) -> bool:
    return cle not in etat["champs"]


def urgent(etat: Dict[str, Any]) -> bool:
    return valeurs(etat).get("ferme_et_securise") is False


def manquants(etat: Dict[str, Any]) -> List[Champ]:
    """Les obligatoires (O, et C actifs) pas encore remplis ni déclarés inconnus, dans l'ordre."""
    liste = [c for c in actifs(etat) if c.niveau in ("O", "C") and _vide(etat, c.cle)]
    # Un champ déjà redemandé deux fois passe après les autres : on ne bloque pas l'entretien dessus.
    liste.sort(key=lambda c: (etat["relances"].get(c.cle, 0) > RELANCES_MAX, ORDRE[c.cle]))
    if urgent(etat):
        liste.sort(key=lambda c: (URGENCE_D_ABORD.index(c.cle) if c.cle in URGENCE_D_ABORD else 99,))
    return liste


def facultatifs(etat: Dict[str, Any]) -> List[Champ]:
    return [c for c in actifs(etat) if c.niveau == "F" and _vide(etat, c.cle)]


# ---- calculé : priorité, service, garantie, alertes ------------------------

SERVICES = {
    "transport": "Logistique", "non_conforme": "ADV", "manquant": "ADV",
    "fonctionnement": "SAV quincaillerie", "etancheite": "SAV technique", "vitrage": "SAV technique",
    "aspect": "Qualité", "motorisation": "Fermetures et motorisation", "autre": "SAV technique",
}
DELAIS_RAPPEL = {"P1": "dans l'heure", "P2": "sous 24 h", "P3": "sous 3 jours ouvrés"}


def priorite(etat: Dict[str, Any]) -> str:
    v = valeurs(etat)
    if v.get("ferme_et_securise") is False:
        return "P1"
    if v.get("nature") == "vitrage" and v.get("constat_vitrage") == "casse" and v.get("etat_pose") == "pose":
        return "P1"
    if v.get("nature") in ("aspect", "autre"):
        return "P3"
    if v.get("nature") in ("non_conforme", "manquant"):
        return "P3" if v.get("etat_pose") != "en_cours" else "P2"
    return "P2"


def _age_mois(iso: str) -> Optional[int]:
    try:
        d = date.fromisoformat(iso if len(iso) == 10 else iso + "-01")
    except ValueError:
        return None
    t = date.today()
    return (t.year - d.year) * 12 + t.month - d.month


def garantie(etat: Dict[str, Any]) -> Optional[str]:
    """Une indication, jamais une décision : la grille du wiki (/garanties/garanties-par-composant.md)."""
    v = valeurs(etat)
    nature = v.get("nature")
    if nature == "fonctionnement":
        texte = "Ferrure ROTO : 10 ans sur le fonctionnement ; autre ferrure : 2 ans"
    elif nature == "vitrage":
        texte = "Vitrage : 10 ans"
    elif nature == "motorisation":
        texte = "Motorisation : 7 ans ; volet roulant : 5 ans"
    elif nature == "etancheite":
        texte = "Structure de la fenêtre : 15 ans (la pose n'est pas couverte par la garantie produit)"
    elif nature == "aspect":
        texte = "Laquage 10 ans (gamme et coloris standards), plaxage 10 ans (5 ans TEXTURAL Exclusive)"
    elif nature in ("transport", "non_conforme", "manquant"):
        return "Hors garantie produit : relève des réserves à la livraison (48 h sur le bordereau, réclamation sous 8 jours)"
    else:
        return None
    mois = _age_mois(v["date_livraison"]) if v.get("date_livraison") else None
    if mois is not None:
        texte += f" — livré il y a environ {mois} mois"
    return texte


def alertes(etat: Dict[str, Any]) -> List[str]:
    """Pour le SAV qui reçoit la fiche. Jamais dites à l'artisan."""
    v = valeurs(etat)
    a: List[str] = []
    if v.get("nature") == "transport":
        if v.get("reserves_bordereau") is False or v.get("moment_decouverte") != "livraison":
            a.append("Réserves non portées sur le bordereau à la livraison : recours transporteur compromis "
                     "(CGV SOPROFEN, art. 3 : 48 h sur le bordereau, confirmées par écrit).")
        elif v.get("reserves_confirmees") is False:
            a.append("Réserves portées sur le bordereau mais pas confirmées par écrit sous 48 h.")
    if v.get("nature") == "etancheite" and v.get("etat_pose") == "pose":
        a.append("Infiltration sur menuiserie posée : vérifier la mise en œuvre (pose, étanchéité périphérique) avant de conclure à un défaut produit.")
    if etat["champs"].get("numero_commande", {}).get("etat") == "inconnu":
        a.append("N° de commande inconnu : à rapprocher par le client final et la date de livraison.")
    for cle, c in etat["champs"].items():
        if c.get("etat") == "deduit" and cle in ("date_livraison", "date_pose"):
            a.append(f"{PAR_CLE[cle].libelle} estimée par l'artisan (approximative).")
    if v.get("ferme_et_securise") is False:
        a.append("URGENCE : la menuiserie ne ferme pas ou le logement n'est pas sécurisé.")
    return a


# ---- ce qui est dit au modèle -----------------------------------------------

def _affiche(champ: Champ, valeur: Any) -> str:
    if champ.choix and valeur in champ.choix:
        return champ.choix[valeur]
    if isinstance(valeur, bool):
        return "oui" if valeur else "non"
    return str(valeur)


def consigne(etat: Dict[str, Any], canal: str) -> str:
    """Ce que le serveur sait de la fiche et ce qu'il faut faire MAINTENANT. Recalculé à chaque
    tour, et après chaque ``noter`` : le modèle n'a jamais à tenir la liste en tête."""
    v = valeurs(etat)
    lignes = ["===== FICHE SAV (tenue par le serveur) ====="]
    lignes.append(f"Date du jour : {date.today().isoformat()}. Canal : {'VOIX (une seule question à la fois)' if canal == 'voix' else 'écrit'}.")
    remplis = [
        f"{PAR_CLE[k].libelle} = {_affiche(PAR_CLE[k], c['v'])}" + (" (à confirmer)" if c["etat"] == "deduit" else "")
        for k, c in etat["champs"].items() if c["etat"] in ("dit", "deduit") and k in PAR_CLE
    ]
    lignes.append("Remplis : " + ("; ".join(remplis) if remplis else "rien"))
    inconnus = [PAR_CLE[k].libelle for k, c in etat["champs"].items() if c["etat"] == "inconnu" and k in PAR_CLE]
    if inconnus:
        lignes.append("Déclarés inconnus : " + "; ".join(inconnus))
    if urgent(etat):
        lignes.append("URGENCE P1 : annonce-le à l'artisan en une phrase (« je la passe en urgence »), "
                      "le téléphone de rappel et l'adresse passent en premier.")
    reste = manquants(etat)
    n = 1 if canal == "voix" else 2
    if reste:
        lignes.append("À DEMANDER MAINTENANT (ne demande que cela, naturellement, sans le réciter) :")
        etat["demandes"] = [c.cle for c in reste[:n]]
        for c in reste[:n]:
            ligne = f"- {c.libelle} : {c.question}"
            if etat["relances"].get(c.cle, 0) >= 1:
                ligne += " (déjà demandé : reformule autrement)"
                if c.inconnu and c.repli:
                    ligne += f" Voie de repli : {c.repli}"
            lignes.append(ligne)
        if len(reste) > n:
            lignes.append(f"(il restera ensuite {len(reste) - n} information(s) obligatoire(s))")
        # Une relance est comptée quand une question est posée sans réponse au tour suivant.
        return "\n".join(lignes)
    # Tous les obligatoires sont là.
    fac = facultatifs(etat)
    if fac and (etat["fac_tour"] is None or etat["fac_tour"] == etat["tour"]):
        etat["fac_tour"] = etat["tour"]
        lignes.append("OBLIGATOIRES COMPLETS. PROPOSE UNE SEULE FOIS, en une seule question groupée, ces informations facultatives : "
                      + "; ".join(c.libelle for c in fac)
                      + ". L'artisan peut répondre « non » ou « c'est tout » : ne relance pas.")
        return "\n".join(lignes)
    lignes.append("COMPLET : tout ce qui est obligatoire est rempli. Appelle `recapituler` maintenant.")
    return "\n".join(lignes)


# ---- la carte du récapitulatif (construite par le code) --------------------

def carte(etat: Dict[str, Any], statut: str = "brouillon") -> Dict[str, Any]:
    v = valeurs(etat)
    sections: List[Dict[str, Any]] = []
    for groupe in GROUPES_ORDRE:
        lignes = []
        for c in actifs(etat):
            if c.groupe != groupe or c.cle not in etat["champs"]:
                continue
            ch = etat["champs"][c.cle]
            if ch["etat"] == "inconnu":
                valeur = "inconnu"
            else:
                valeur = _affiche(c, ch["v"])
            lignes.append({"cle": c.cle, "label": c.libelle, "valeur": valeur, "etat": ch["etat"]})
        if lignes:
            sections.append({"titre": groupe, "lignes": lignes})
    prio = priorite(etat)
    nature = v.get("nature", "autre")
    return {
        "statut": statut,
        "numero": etat.get("numero"),
        "priorite": prio,
        "service": SERVICES.get(nature, "SAV technique"),
        "rappel": DELAIS_RAPPEL[prio],
        "titre": NATURES.get(nature, "SAV"),
        "sections": sections,
        "manquants": [c.libelle for c in manquants(etat)],
        "a_confirmer": [PAR_CLE[k].libelle for k, c in etat["champs"].items() if c["etat"] == "deduit" and k in PAR_CLE],
        "garantie": garantie(etat),
        "alertes": alertes(etat),
    }


def resume_dit(etat: Dict[str, Any]) -> str:
    """De quoi le modèle fait un récapitulatif parlé : trois phrases au plus."""
    v = valeurs(etat)
    c = carte(etat)
    nature = NATURES.get(v.get("nature", ""), "problème").lower()
    return (
        f"{TYPES_ELEMENT.get(v.get('type_element', ''), 'menuiserie')} « {v.get('emplacement', '')} » chez "
        f"{v.get('client_final', '')} à {v.get('ville', '')}, {nature} : {v.get('description', '')}. "
        f"Attendu : {ATTENDUS.get(v.get('attendu', ''), '')}. Priorité {c['priorite']}, {c['service']}, "
        f"rappel {c['rappel']} au {v.get('telephone', '')}."
        + (f" À confirmer : {', '.join(c['a_confirmer'])}." if c["a_confirmer"] else "")
    )


# ---------------------------------------------------------------------------
# Persistance : l'état est porté par les messages de la conversation
# ---------------------------------------------------------------------------

def charger_etat(session: Session, conversation_id: int, utilisateur: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    lignes = session.exec(
        select(Message)
        .where(Message.conversation_id == conversation_id, Message.role == "assistant")
        .order_by(Message.created_at.desc(), Message.id.desc())
    ).all()
    for m in lignes:
        etat = (m.metadata_json or {}).get("sav")
        if etat:
            return json.loads(json.dumps(etat))
    return etat_neuf(utilisateur)


def numero_sav(conversation_id: int) -> str:
    return f"SAV-{datetime.now():%y%m%d}-{conversation_id:04d}"


CONFIRMATIONS = {
    "oui", "oui c'est bon", "oui je valide", "je valide", "valide", "valider", "ok", "ok c'est bon", "c'est bon",
    "parfait", "oui parfait", "d'accord", "oui d'accord", "oui valide", "tout est bon", "oui tout est bon",
    "oui c'est correct", "c'est correct", "oui merci", "go", "envoie", "oui envoyez", "validez", "oui validez",
}


def est_confirmation(texte: str) -> bool:
    t = re.sub(r"[.!,;]+", " ", _norm(texte)).replace("’", "'")
    t = re.sub(r"\s+", " ", t).strip()
    return t in {_norm(c) for c in CONFIRMATIONS}


# ---------------------------------------------------------------------------
# Les outils du modèle
# ---------------------------------------------------------------------------

def _schema_champ(c: Champ) -> Dict[str, Any]:
    desc = c.libelle + (f" ({c.aide})" if c.aide else "")
    if c.choix:
        return {"type": "string", "enum": list(c.choix), "description": desc}
    if c.valide is _bool:
        return {"type": "boolean", "description": desc}
    if c.valide is _quantite:
        return {"type": "integer", "description": desc}
    if c.valide is _date_iso:
        return {"type": "string", "description": desc + " — AAAA-MM-JJ, ou AAAA-MM si approximatif"}
    if c.valide is _telephone:
        return {"type": "string", "description": desc + " — 10 chiffres"}
    if c.valide is _code_postal:
        return {"type": "string", "description": desc + " — 5 chiffres"}
    return {"type": "string", "description": desc}


TOOLS: List[Dict[str, Any]] = [
    {"type": "function", "function": {
        "name": "noter",
        "description": "Écrit dans la fiche SAV ce que l'artisan vient de dire (plusieurs champs d'un coup si besoin), ou corrige une valeur. "
                       "À appeler DÈS que l'artisan donne une information. Ne note jamais une valeur qu'il n'a pas donnée ou dont on peut raisonnablement douter.",
        "parameters": {"type": "object", "properties": {
            "champs": {"type": "object", "properties": {c.cle: _schema_champ(c) for c in CHAMPS}, "additionalProperties": False},
            "deduits": {"type": "array", "items": {"type": "string", "enum": [c.cle for c in CHAMPS]},
                        "description": "Les champs que tu as déduits ou estimés au lieu de les recevoir tels quels (date approximative, nature devinée…) : ils seront confirmés au récapitulatif."},
        }, "required": ["champs"]}}},
    {"type": "function", "function": {
        "name": "inconnu",
        "description": "L'artisan ne sait pas ou ne veut pas répondre sur ces champs.",
        "parameters": {"type": "object", "properties": {
            "champs": {"type": "array", "items": {"type": "string", "enum": [c.cle for c in CHAMPS]}}},
            "required": ["champs"]}}},
    {"type": "function", "function": {
        "name": "recapituler",
        "description": "Affiche à l'écran la fiche récapitulative. À appeler quand le serveur dit COMPLET, ou quand l'artisan demande à voir la fiche.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "valider",
        "description": "Enregistre la fiche. UNIQUEMENT après que l'artisan a vu le récapitulatif et a dit oui clairement.",
        "parameters": {"type": "object", "properties": {}}}},
]


def _args(call: Dict[str, Any]) -> Tuple[str, Dict[str, Any], Optional[str]]:
    fonction = call.get("function") or {}
    nom = fonction.get("name") or ""
    brut = fonction.get("arguments") or "{}"
    try:
        args = json.loads(brut) if isinstance(brut, str) else dict(brut)
        if not isinstance(args, dict):
            raise ValueError
    except (ValueError, TypeError):
        return nom, {}, "Arguments illisibles : renvoie un objet JSON valide."
    return nom, args, None


def etat_public(etat: Dict[str, Any]) -> Dict[str, Any]:
    """Ce que le panneau « Fiche SAV » affiche : les champs actifs, leur état, le décompte."""
    champs = []
    obligatoires = remplis = 0
    for c in actifs(etat):
        ch = etat["champs"].get(c.cle)
        e = ch["etat"] if ch else "vide"
        if c.niveau in ("O", "C"):
            obligatoires += 1
            remplis += 1 if ch else 0
        champs.append({
            "cle": c.cle, "groupe": c.groupe, "libelle": c.libelle, "niveau": "O" if c.niveau in ("O", "C") else "F",
            "etat": e, "valeur": _affiche(c, ch["v"]) if ch and e != "inconnu" else ("inconnu" if ch else ""),
        })
    return {"champs": champs, "obligatoires": obligatoires, "remplis": remplis, "urgent": urgent(etat),
            "priorite": priorite(etat), "groupes": GROUPES_ORDRE}


# ---------------------------------------------------------------------------
# Le tour
# ---------------------------------------------------------------------------

def sse(obj: Dict[str, Any]) -> str:
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"


def consignes(canal: str) -> str:
    texte = (PROMPTS / "sav_consignes.md").read_text(encoding="utf-8") + "\n\n" + (PROMPTS / "sav_guide.md").read_text(encoding="utf-8")
    if canal == "voix":
        texte = (PROMPTS / "sav_vocal.md").read_text(encoding="utf-8") + "\n\n" + texte
    return texte


@dataclass
class SavTurn:
    """Un tour SAV. ``run()`` rend des événements SSE ; ``etat`` est l'état de la fiche APRÈS
    le tour, que l'appelant persiste dans ``extra``."""

    question: str
    history: List[Dict[str, str]]
    etat: Dict[str, Any]
    conversation_id: int
    canal: str = "ecrit"
    model: str = ""
    stream_fn: Optional[Callable[..., AsyncIterator[str]]] = None
    text: str = ""
    sources: List[Dict[str, Any]] = field(default_factory=list)
    anomalies: List[Dict[str, str]] = field(default_factory=list)
    trace: Dict[str, Any] = field(default_factory=dict)
    extra: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.model:
            self.model = settings.MODEL_FAST

    # ---- outils ----
    def _noter(self, args: Dict[str, Any]) -> Tuple[str, bool]:
        champs = args.get("champs") if isinstance(args.get("champs"), dict) else {}
        deduits = {d for d in (args.get("deduits") or []) if isinstance(d, str)}
        acceptes: List[str] = []
        refus: List[str] = []
        for cle, brut in champs.items():
            if brut is None or (isinstance(brut, str) and not brut.strip()):
                continue
            valeur, erreur = valider_champ(cle, brut)
            if erreur:
                refus.append(erreur)
                continue
            # Une date pose avant la livraison est incohérente.
            v = valeurs(self.etat)
            if cle == "date_pose" and v.get("date_livraison") and valeur[:7] < v["date_livraison"][:7]:
                refus.append("date_pose : antérieure à la livraison, redemande")
                continue
            if cle == "date_livraison" and v.get("date_pose") and valeur[:7] > v["date_pose"][:7]:
                refus.append("date_livraison : postérieure à la pose déjà notée, incohérent : "
                             "demande à l'artisan de préciser laquelle des deux dates est juste")
                continue
            self.etat["champs"][cle] = {"v": valeur, "etat": "deduit" if cle in deduits else "dit"}
            acceptes.append(cle)
        if acceptes:
            # Toute modification après un récapitulatif l'invalide : il faudra le remontrer.
            self.etat["recap_tour"] = None
            # Une nature qui change retire les champs de l'ancienne branche.
            actifs_cles = {c.cle for c in actifs(self.etat)}
            for cle in list(self.etat["champs"]):
                if cle not in actifs_cles:
                    del self.etat["champs"][cle]
        sortie = []
        if acceptes:
            sortie.append("Noté : " + ", ".join(PAR_CLE[c].libelle for c in acceptes) + ".")
        if refus:
            sortie.append("REFUSÉ : " + " ; ".join(refus) + ".")
        if not acceptes and not refus:
            sortie.append("Rien à noter.")
        sortie.append(consigne(self.etat, self.canal))
        return "\n".join(sortie), bool(acceptes)

    def _inconnu(self, args: Dict[str, Any]) -> Tuple[str, bool]:
        sortie = []
        change = False
        for cle in args.get("champs") or []:
            champ = PAR_CLE.get(cle)
            if champ is None:
                continue
            if champ.inconnu or champ.niveau == "F":
                self.etat["champs"][cle] = {"v": None, "etat": "inconnu"}
                change = True
                sortie.append(f"{champ.libelle} : inconnu enregistré." + (f" {champ.repli}" if champ.repli else ""))
            else:
                n = self.etat["relances"].get(cle, 0) + 1
                self.etat["relances"][cle] = n
                if n > RELANCES_MAX:
                    self.etat["champs"][cle] = {"v": None, "etat": "inconnu"}
                    change = True
                    sortie.append(f"{champ.libelle} : toujours inconnu, laissé en attente (il figurera en tête du récapitulatif).")
                else:
                    sortie.append(f"{champ.libelle} est obligatoire : redemande autrement ({n}/{RELANCES_MAX}).")
        if change:
            self.etat["recap_tour"] = None
        sortie.append(consigne(self.etat, self.canal))
        return "\n".join(sortie), change

    def _recapituler(self) -> Tuple[str, Optional[Dict[str, Any]]]:
        reste = manquants(self.etat)
        if reste:
            return ("Pas encore : il manque " + ", ".join(c.libelle for c in reste) + ".\n" + consigne(self.etat, self.canal), None)
        self.etat["recap_tour"] = self.etat["tour"]
        return ("Le récapitulatif est affiché à l'écran. Dis-le en deux ou trois phrases au plus, à partir de ceci : "
                + resume_dit(self.etat) + " Puis demande si tu valides la fiche. Ne lis pas la carte.", carte(self.etat))

    def _valider(self) -> Tuple[str, Optional[Dict[str, Any]]]:
        if manquants(self.etat):
            return "Impossible : il manque des informations obligatoires.\n" + consigne(self.etat, self.canal), None
        if self.etat.get("recap_tour") is None or self.etat["recap_tour"] >= self.etat["tour"]:
            return "Impossible : l'artisan n'a pas encore vu le récapitulatif. Appelle `recapituler`, puis attends son accord.", None
        return self._enregistrer()

    def _enregistrer(self) -> Tuple[str, Dict[str, Any]]:
        self.etat["numero"] = numero_sav(self.conversation_id)
        c = carte(self.etat, "validee")
        v = valeurs(self.etat)
        return (f"Fiche enregistrée sous le numéro {self.etat['numero']}. Dis-le, avec le service ({c['service']}), la priorité {c['priorite']} "
                f"et le rappel {c['rappel']} au {v.get('telephone', '')}, puis demande s'il y a autre chose."), c

    # ---- le tour ----
    async def run(self) -> AsyncIterator[str]:
        t0 = time.perf_counter()
        self.etat["tour"] += 1
        # Une question posée au tour précédent et restée sans réponse compte comme une relance ;
        # au-delà, un champ qui admet « inconnu » est déclaré inconnu.
        for cle in self.etat.pop("demandes", []):
            if _vide(self.etat, cle):
                n = self.etat["relances"].get(cle, 0) + 1
                self.etat["relances"][cle] = n
                if n > RELANCES_MAX and PAR_CLE[cle].inconnu:
                    self.etat["champs"][cle] = {"v": None, "etat": "inconnu"}
        deja_valide = bool(self.etat.get("numero"))
        if deja_valide and not est_confirmation(self.question):
            # Une nouvelle déclaration : fiche vierge (le compte reste pré-rempli).
            self.etat.clear()
            self.etat.update(etat_neuf())
            self.etat["tour"] = 1

        # Validation par le code : « oui » juste après le récapitulatif. Aucun modèle.
        if (est_confirmation(self.question) and self.etat.get("recap_tour") is not None
                and self.etat["recap_tour"] == self.etat["tour"] - 1 and not manquants(self.etat)
                and not self.etat.get("numero")):
            resume, cartes = self._enregistrer()
            c = cartes
            v = valeurs(self.etat)
            self.text = (f"C'est enregistré sous le numéro {self.etat['numero']}. Votre demande part au service {c['service']} "
                         f"en priorité {c['priorite']} : vous serez rappelé {c['rappel']} au {v.get('telephone', '')}. "
                         "Y a-t-il autre chose ?")
            yield sse({"fiche": etat_public(self.etat)})
            yield sse({"recapitulatif": c})
            yield sse({"message": {"content": self.text}})
            yield sse({"sources": [], "anomalies": []})
            self.extra = {"sav": self.etat, "recap": c, "sav_valide": self.etat["numero"], "fiche": etat_public(self.etat)}
            self.trace = {"sav": {"valide_par": "code", "duree_ms": int((time.perf_counter() - t0) * 1000)}}
            return

        stream_fn = self.stream_fn or chat_stream
        bloc = consigne(self.etat, self.canal)
        working: List[Dict[str, Any]] = (
            [{"role": "system", "content": consignes(self.canal)}]
            + list(self.history)
            + [{"role": "user", "content": self.question + "\n\n" + bloc}]
        )
        yield sse({"fiche": etat_public(self.etat)})
        cumul = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0, "appels": 0}
        appels_outils: List[Dict[str, Any]] = []
        carte_emise: Optional[Dict[str, Any]] = None
        premier_token_ms: Optional[int] = None

        for appel in range(1, MAX_APPELS + 1):
            options: Dict[str, Any] = {"tools": TOOLS, "tool_choice": "auto", "prompt_cache_key": "sav-" + self.canal,
                # Un entretien de formulaire n'a pas besoin de raisonner longtemps : la latence compte.
                "reasoning_effort": "low"}
            if appel == MAX_APPELS:
                options.pop("tools"), options.pop("tool_choice")
            texte_parts: List[str] = []
            tool_calls: List[Dict[str, Any]] = []
            usage: Dict[str, Any] = {}
            async for brut in stream_fn(
                "", model=self.model, context=working, max_tokens=4000, temperature=0.2, **options,
            ):
                try:
                    data = json.loads(brut)
                except (TypeError, json.JSONDecodeError):
                    continue
                if data.get("tool_calls"):
                    tool_calls = data["tool_calls"]
                elif data.get("usage"):
                    usage = data["usage"]
                else:
                    contenu = (data.get("message") or {}).get("content")
                    if contenu:
                        if premier_token_ms is None:
                            premier_token_ms = int((time.perf_counter() - t0) * 1000)
                        texte_parts.append(contenu)
                        yield sse({"message": {"content": contenu}})
            cumul["prompt_tokens"] += usage.get("prompt_tokens") or 0
            cumul["completion_tokens"] += usage.get("completion_tokens") or 0
            details = usage.get("prompt_tokens_details") or {}
            cumul["cached_tokens"] += (details.get("cached_tokens") if isinstance(details, dict) else 0) or usage.get("num_cached_tokens") or 0
            cumul["appels"] += 1
            texte = "".join(texte_parts)

            if not tool_calls:
                self.text = texte
                break

            if texte.strip():
                yield sse({"reset": True})
            working.append({"role": "assistant", "content": texte, "tool_calls": tool_calls})
            for call in tool_calls:
                nom, args, erreur = _args(call)
                cartes: Optional[Dict[str, Any]] = None
                if erreur:
                    resultat = erreur
                elif nom == "noter":
                    resultat, _ = self._noter(args)
                    yield sse({"fiche": etat_public(self.etat)})
                elif nom == "inconnu":
                    resultat, _ = self._inconnu(args)
                    yield sse({"fiche": etat_public(self.etat)})
                elif nom == "recapituler":
                    resultat, cartes = self._recapituler()
                elif nom == "valider":
                    resultat, cartes = self._valider()
                else:
                    resultat = f"Outil inconnu : {nom}"
                if cartes is not None:
                    carte_emise = cartes
                    yield sse({"fiche": etat_public(self.etat)})
                    yield sse({"recapitulatif": cartes})
                appels_outils.append({"outil": nom, "args": args, "resultat": resultat[:300]})
                working.append({"role": "tool", "tool_call_id": call.get("id", ""), "name": nom, "content": resultat})

        if not self.text.strip():
            # Le modèle n'a rien dit après ses outils : le serveur dit la suite.
            reste = manquants(self.etat)
            self.text = (reste[0].question if reste else "La fiche est complète. Souhaitez-vous la valider ?")
            yield sse({"message": {"content": self.text}})

        yield sse({"sources": [], "anomalies": []})
        self.extra = {"sav": self.etat, "fiche": etat_public(self.etat)}
        if carte_emise is not None:
            self.extra["recap"] = carte_emise
            if carte_emise.get("statut") == "validee":
                self.extra["sav_valide"] = self.etat["numero"]
        self.trace = {"sav": {
            **cumul, "outils": appels_outils, "premier_token_ms": premier_token_ms,
            "duree_ms": int((time.perf_counter() - t0) * 1000),
            "manquants": [c.cle for c in manquants(self.etat)],
        }}
