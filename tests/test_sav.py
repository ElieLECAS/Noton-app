"""Le mode SAV : les règles de la fiche (sans modèle) et le tour d'outils (modèle scénarisé)."""
from __future__ import annotations

import asyncio
import json

from app.services import sav_service as sv
from app.services.sav_service import SavTurn


def _ev(chunks):
    return [json.loads(c[6:]) for c in chunks if c.startswith("data: ")]


def _outil(nom, arguments, identifiant="c1"):
    return {"id": identifiant, "type": "function",
            "function": {"name": nom, "arguments": json.dumps(arguments, ensure_ascii=False)}}


def _scenario(*appels):
    """Un modèle factice : chaque appel rend soit un texte, soit des appels d'outils."""
    restants = list(appels)

    async def flux(_m, **_k):
        a = restants.pop(0)
        if isinstance(a, str):
            yield json.dumps({"message": {"content": a}})
        else:
            yield json.dumps({"tool_calls": a})
        yield json.dumps({"usage": {"prompt_tokens": 10, "completion_tokens": 5}})
    return flux


def _tour(etat, texte, scenario, canal="ecrit"):
    t = SavTurn(question=texte, history=[], etat=etat, conversation_id=7, canal=canal, stream_fn=scenario)

    async def go():
        return [c async for c in t.run()]
    return t, _ev(asyncio.run(go()))


COMPLET = {
    "nature": "fonctionnement", "description": "la fenêtre frotte en bas", "ferme_et_securise": True,
    "moment_decouverte": "apres_mise_en_service", "symptome": "frotte", "position": "bas",
    "deja_tente": "réglage de la paumelle basse", "emplacement": "cuisine", "type_element": "fenetre",
    "ouverture": "oscillo_battant", "client_final": "M. Durand", "adresse_rue": "12 rue des Lilas",
    "code_postal": "76000", "ville": "Rouen", "numero_commande": "AR-4521", "date_livraison": "2026-10-15",
    "etat_pose": "pose", "date_pose": "2026-11-02", "societe": "Menuiserie Lefèvre", "contact": "Paul Lefèvre",
    "telephone": "06 12 34 56 78", "attendu": "intervention",
}


def _etat_avec(champs, deduits=()):
    etat = sv.etat_neuf()
    for k, v in champs.items():
        val, err = sv.valider_champ(k, v)
        assert err is None, (k, err)
        etat["champs"][k] = {"v": val, "etat": "deduit" if k in deduits else "dit"}
    return etat


# ---- validation ------------------------------------------------------------

def test_validation_telephone_cp_date():
    assert sv.valider_champ("telephone", "0612345678") == ("06 12 34 56 78", None)
    assert sv.valider_champ("telephone", "+33 6 12 34 56 78")[0] == "06 12 34 56 78"
    assert sv.valider_champ("telephone", "061234")[1]
    assert sv.valider_champ("code_postal", "7600")[1]
    assert sv.valider_champ("date_livraison", "2999-01-01")[1]
    assert sv.valider_champ("date_livraison", "2026-10")[1] is None
    assert sv.valider_champ("nature", "Fonctionnement")[0] == "fonctionnement"
    assert sv.valider_champ("nature", "n'importe quoi")[1]
    assert sv.valider_champ("ferme_et_securise", "non")[0] is False
    assert sv.valider_champ("champ_bidon", "x")[1]


# ---- manquants, ordre, branches ---------------------------------------------

def test_premier_tour_demande_le_constat_d_abord():
    etat = sv.etat_neuf()
    assert [c.cle for c in sv.manquants(etat)][:2] == ["nature", "description"]


def test_la_nature_ouvre_sa_branche_et_pas_les_autres():
    etat = _etat_avec({"nature": "etancheite"})
    cles = {c.cle for c in sv.manquants(etat)}
    assert {"localisation_fuite", "conditions_fuite", "deja_tente"} <= cles
    assert not cles & {"reserves_bordereau", "symptome", "piece_manquante"}


def test_champs_conditionnels_de_pose_et_de_type():
    etat = _etat_avec({"etat_pose": "non_pose", "type_element": "volet_roulant"})
    cles = {c.cle for c in sv.manquants(etat)}
    assert "date_pose" not in cles and "ouverture" not in cles
    etat = _etat_avec({"etat_pose": "pose", "type_element": "fenetre"})
    assert {"date_pose", "ouverture"} <= {c.cle for c in sv.manquants(etat)}


def test_urgence_met_telephone_et_adresse_en_tete():
    etat = _etat_avec({"nature": "fonctionnement", "ferme_et_securise": False})
    assert sv.priorite(etat) == "P1"
    assert [c.cle for c in sv.manquants(etat)][:2] == ["telephone", "adresse_rue"]
    assert "URGENCE P1" in sv.consigne(etat, "ecrit")


def test_voix_une_seule_question():
    etat = sv.etat_neuf()
    assert sv.consigne(etat, "voix").count("\n- ") == 1
    assert sv.consigne(etat, "ecrit").count("\n- ") == 2


def test_compte_prerempli_a_confirmer():
    etat = sv.etat_neuf({"username": "paul", "email": "paul@x.fr"})
    assert etat["champs"]["contact"]["etat"] == "deduit"
    assert "contact" not in {c.cle for c in sv.manquants(etat)}


def test_complet_puis_facultatifs_une_seule_fois():
    etat = _etat_avec(COMPLET)
    assert sv.manquants(etat) == []
    etat["tour"] = 5
    assert "PROPOSE UNE SEULE FOIS" in sv.consigne(etat, "ecrit")
    etat["tour"] = 6   # le tour suivant : plus de relance des facultatifs
    assert "COMPLET" in sv.consigne(etat, "ecrit")


# ---- calculé -----------------------------------------------------------------

def test_service_garantie_et_alertes():
    etat = _etat_avec(COMPLET)
    c = sv.carte(etat)
    assert c["service"] == "SAV quincaillerie" and c["priorite"] == "P2"
    assert "Ferrure ROTO : 10 ans" in c["garantie"]
    transport = _etat_avec({"nature": "transport", "moment_decouverte": "stockage", "reserves_bordereau": False,
                            "etat_pose": "non_pose"})
    assert any("Réserves non portées" in a for a in sv.alertes(transport))
    assert sv.carte(transport)["service"] == "Logistique"
    vitre = _etat_avec({"nature": "vitrage", "constat_vitrage": "casse", "etat_pose": "pose"})
    assert sv.priorite(vitre) == "P1"


# ---- le tour -----------------------------------------------------------------

def test_noter_remplit_refuse_et_demande_la_suite():
    etat = sv.etat_neuf()
    scenario = _scenario(
        [_outil("noter", {"champs": {"nature": "fonctionnement", "emplacement": "cuisine",
                                     "client_final": "M. Durand", "ville": "Rouen", "code_postal": "7600"}})],
        "Merci. Quelle est l'adresse ?",
    )
    t, ev = _tour(etat, "Une fenêtre de cuisine chez M. Durand à Rouen frotte", scenario)
    assert etat["champs"]["nature"]["v"] == "fonctionnement"
    assert "code_postal" not in etat["champs"]          # refusé : 4 chiffres
    assert t.trace["sav"]["outils"][0]["resultat"].count("REFUSÉ") == 1
    assert any(e.get("fiche") for e in ev) and ev[-1] == {"sources": [], "anomalies": []}
    assert t.text.startswith("Merci")


def test_changer_de_nature_retire_l_ancienne_branche():
    etat = _etat_avec({"nature": "fonctionnement", "symptome": "frotte"})
    scenario = _scenario([_outil("noter", {"champs": {"nature": "vitrage"}})], "Compris, le vitrage.")
    _tour(etat, "non en fait c'est le vitrage", scenario)
    assert "symptome" not in etat["champs"]


def test_recapituler_refuse_tant_qu_il_manque_quelque_chose():
    etat = sv.etat_neuf()
    scenario = _scenario([_outil("recapituler", {})], "Il me manque encore quelques informations.")
    _, ev = _tour(etat, "montre la fiche", scenario)
    assert not any(e.get("recapitulatif") for e in ev)


def test_valider_exige_un_recapitulatif_vu_au_tour_precedent():
    etat = _etat_avec(COMPLET)
    etat["tour"] = 3
    # même tour : refusé
    scenario = _scenario([_outil("recapituler", {}), _outil("valider", {}, "c2")], "Voilà.")
    t, ev = _tour(etat, "montre-moi la fiche", scenario)
    assert etat["numero"] is None
    assert [e for e in ev if e.get("recapitulatif")][0]["recapitulatif"]["statut"] == "brouillon"


def test_confirmation_apres_recap_valide_sans_modele():
    etat = _etat_avec(COMPLET)
    etat["tour"], etat["recap_tour"] = 4, 4

    def interdit(*_a, **_k):
        raise AssertionError("aucun appel de modèle attendu")
    t, ev = _tour(etat, "Oui, je valide !", interdit)
    c = [e for e in ev if e.get("recapitulatif")][0]["recapitulatif"]
    assert c["statut"] == "validee" and c["numero"].startswith("SAV-") and etat["numero"] == c["numero"]
    assert "Y a-t-il autre chose" in t.text and t.extra["sav_valide"] == c["numero"]


def test_oui_hors_recap_ne_valide_pas():
    etat = _etat_avec(COMPLET)
    etat["tour"], etat["recap_tour"] = 6, 2     # le récap date de plusieurs tours
    _tour(etat, "oui", _scenario("D'accord. Je vous montre la fiche ?"))
    assert etat["numero"] is None


def test_nouvelle_declaration_apres_validation():
    etat = _etat_avec(COMPLET)
    etat["numero"], etat["tour"] = "SAV-1", 5
    _tour(etat, "J'ai un autre problème, une porte qui ne ferme plus", _scenario("Je vous écoute."))
    assert etat["numero"] is None and "nature" not in etat["champs"]


def test_inconnu_obligatoire_non_admis_est_redemande():
    etat = sv.etat_neuf()
    scenario = _scenario([_outil("inconnu", {"champs": ["telephone", "numero_commande"]})], "D'accord.")
    t, _ = _tour(etat, "je sais pas", scenario)
    assert "telephone" not in etat["champs"]                      # obligatoire : redemandé
    assert etat["champs"]["numero_commande"]["etat"] == "inconnu"  # inconnu admis, avec repli
    assert "étiquette" in t.trace["sav"]["outils"][0]["resultat"]


def test_schema_des_outils_couvre_tous_les_champs():
    props = sv.TOOLS[0]["function"]["parameters"]["properties"]["champs"]["properties"]
    assert set(props) == set(sv.PAR_CLE)
    assert props["nature"]["enum"] == list(sv.NATURES)


def test_livraison_posterieure_a_la_pose_est_refusee():
    etat = _etat_avec({"etat_pose": "pose", "date_pose": "2026-11"})
    scenario = _scenario([_outil("noter", {"champs": {"date_livraison": "2026-12-01"}})], "Quelle date est la bonne ?")
    t, _ = _tour(etat, "livrée il y a trois semaines", scenario)
    assert "date_livraison" not in etat["champs"]
    assert "incohérent" in t.trace["sav"]["outils"][0]["resultat"]
