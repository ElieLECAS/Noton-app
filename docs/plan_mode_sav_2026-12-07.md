# Mode SAV — prise de déclaration guidée, texte et voix (07/12/2026)

**Statut : PROPOSÉ, rien codé.** Démo de faisabilité : un artisan poseur déclare un SAV à LIA, par
écrit ou à voix haute ; LIA mène l'entretien, remplit une fiche SAV professionnelle, revient sur ce
qui manque, et finit par un récapitulatif **visuel** à valider — y compris dans le vocal.

## 1. Le principe en cinq phrases

1. **Le modèle parle, le code tient la fiche.** Le modèle extrait et formule ; ce qui est
   obligatoire, l'ordre, ce qui manque, le service destinataire, la priorité et la garantie sont
   calculés par le serveur à partir d'un modèle Pydantic. Même philosophie que les anomalies
   injectées : le garde-fou ne dépend pas de la discipline du modèle.
2. **Un formulaire unique à branches**, pas un routeur suivi d'agents spécialisés : un tronc commun
   (demandeur, chantier, commande, éléments) et un bloc « constat » dont la forme dépend de la
   nature du problème (union discriminée Pydantic). Le routage est une **sortie** calculée, pas une
   étape de dialogue.
3. **PydanticAI** porte la boucle : un agent, cinq outils typés, la validation Pydantic renvoie ses
   erreurs au modèle en français pour qu'il redemande naturellement.
4. **Un mini-wiki SAV en CAG** (~5 000 tokens, dans le prompt permanent, en cache) : politique,
   garanties, non-défauts, premiers gestes, photos à demander, vocabulaire de chantier. Le wiki
   complet n'est pas interrogé : chaque tour = un ou deux appels, instantané.
5. **Le récapitulatif est rendu par le code, pas écrit par le modèle** : une carte construite depuis
   la fiche validée, la même dans le chat et dans le vocal ; la voix n'en dit qu'un résumé de trois
   phrases et demande « je valide ? ».

Le mode SAV est un **mode à part** : il ne touche pas au tour de chat wiki (les trois outils, la
règle « rien de plus » restent intacts). Il réutilise le transport (SSE), la persistance des
conversations, la transcription et la synthèse Voxtral.

## 2. Qui parle à qui

L'interlocuteur est **l'artisan poseur**, client professionnel de PROFERM, souvent sur le chantier,
téléphone à la main. Il connaît son client final et son chantier ; il connaît rarement par cœur le
numéro de commande. Il a déjà tenté un réglage. Il veut une réponse en deux minutes, pas un
questionnaire de 40 champs.

Conséquences de conception :

- on **le laisse raconter d'abord** (« Dites-moi ce qui se passe ») : son premier message contient
  souvent cinq champs d'un coup ;
- tout ce que le compte connaît est **pré-rempli** (nom, e-mail, société si on l'a) et seulement
  confirmé au récapitulatif ;
- une information inconnue a toujours une **voie de repli** (pas de numéro de commande → étiquette
  du châssis, ou nom du client + date de livraison approximative) ;
- on ne demande **jamais deux fois** ce qui est dit, et jamais plus de deux choses par tour (une
  seule à l'oral).

## 3. Le formulaire

Trois niveaux pour chaque champ :

- **O — obligatoire** : la fiche ne se valide pas sans (valeur, ou « inconnu » quand c'est admis) ;
- **C — conditionnel** : obligatoire selon la nature ou une réponse précédente ;
- **F — facultatif** : proposé **une fois**, groupé, jamais relancé.

Et cinq états par champ : `vide` · `dit` (l'artisan l'a dit) · `deduit` (le modèle l'a inféré, à
confirmer au récap) · `inconnu` (demandé, il ne sait pas) · `calcule` (le serveur, jamais demandé).

### A. Demandeur

| Champ | Niv. | Note |
| --- | --- | --- |
| Société (raison sociale) | O | pré-rempli si le compte la porte |
| Nom du contact | O | pré-rempli (compte) |
| Téléphone pour le rappel | O | 10 chiffres FR normalisés ; relu à voix haute |
| E-mail | F | pré-rempli (compte) |
| N° de compte client PROFERM | F | |

### B. Chantier

| Champ | Niv. | Note |
| --- | --- | --- |
| Client final (nom) ou référence chantier | O | « chez M. Durand », « résidence Les Tilleuls » |
| Adresse de pose : rue, code postal, ville | O | CP 5 chiffres ; relue à voix haute |
| Type de chantier : neuf / rénovation | F | utile au technique (pose sur dormant existant) |
| Contact sur place (nom, téléphone) | F | si différent du demandeur |
| Accès : étage, nacelle, échafaudage, contraintes | F | pour une intervention |
| Disponibilités pour une intervention | F | |

### C. Commande et traçabilité

| Champ | Niv. | Note |
| --- | --- | --- |
| **Un parmi** : n° de commande, n° d'AR, n° de BL, n° de facture, n° d'étiquette de châssis | O | inconnu admis → « à rapprocher par le SAV » si client + date fournis |
| Date de livraison | O | une date approximative est acceptée (« il y a trois semaines » → date estimée, état `deduit`) |
| État de la pose : non posé / en cours / posé | O | |
| Date de pose ou de mise en service | C | si posé |

### D. Éléments concernés (1 à n)

| Champ | Niv. | Note |
| --- | --- | --- |
| Repère ou emplacement (« cuisine », « repère 3 », « 1er étage gauche ») | O | |
| Type : fenêtre, porte-fenêtre, coulissant, porte d'entrée, volet roulant, BSO, moustiquaire, fixe | O | |
| Ouverture : battant, oscillo-battant, soufflet, coulissant, galandage | C | si fenêtre / porte-fenêtre |
| Matériau : PVC, alu, hybride | F | souvent déduit de la gamme |
| Gamme / système (PERFORM, LUMINE65, SOLEAL…) | F | déduit si dit ; reconnu par le vocabulaire du wiki |
| Dimensions L × H | C | si non-conformité de cote |
| Coloris int. / ext. | C | si aspect ou non-conformité de coloris |
| Quantité concernée | F | défaut 1 |

### E. Constat (par élément)

Tronc commun :

| Champ | Niv. | Note |
| --- | --- | --- |
| **Nature** (voir § 4) | O | choisie par le modèle dans une liste fermée ; confirmée si ambiguë |
| Description dans les mots de l'artisan | O | gardée telle quelle |
| Moment de découverte : à la livraison, au stockage, à la pose, après la mise en service | O | pilote la garantie et les réserves |
| La menuiserie ferme-t-elle / le logement est-il hors d'eau et sécurisé ? | O | « non » → priorité P1 |
| Ce qui a déjà été tenté | C | obligatoire pour fonctionnement, étanchéité, motorisation |

Branches (champs propres à la nature) :

| Nature | Champs de la branche |
| --- | --- |
| Casse / dommage transport | réserves portées sur le bordereau (O), réserves confirmées par écrit (O), emballage endommagé (F) |
| Non-conformité de commande | ce qui était commandé (O), ce qui a été reçu (O), cote mesurée (C : cote) |
| Pièce manquante | pièce (O), quantité (O), référence si connue (F) |
| Fonctionnement / quincaillerie | symptôme (ferme dur, frotte, poignée bloquée, fausse manœuvre, ouvrant tombé) (O), position concernée (O), réglage tenté (O) |
| Étanchéité eau / air | où (bas, angle, jonction maçonnerie, entre ouvrants) (O), conditions (pluie battante, vent, toujours) (O), type de pose (applique, tunnel, feuillure, rénovation) (O), drainages dégagés (F) |
| Vitrage | constat (casse, rayure, buée entre les verres, condensation ext./int.) (O), face (O) |
| Aspect / surface | défaut (rayure, laquage, plaxage décollé, teinte) (O), face (O) |
| Motorisation / volet | ce qui ne marche pas (O), alimentation vérifiée (O), commande filaire / radio / solaire (F), bips ou voyant (F) |
| Autre | description seule |

### F. Pièces jointes

| Champ | Niv. | Note |
| --- | --- | --- |
| Photo d'ensemble | C | O pour transport, vitrage, aspect, non-conformité |
| Photo du détail | C | idem |
| Photo de l'étiquette du châssis | F | demandée si aucune référence de commande |
| Vidéo | F | utile pour fonctionnement, motorisation |

À l'oral, les photos ne se dictent pas : la fiche peut être validée **« photos attendues »** et la
carte du récapitulatif porte le bouton d'ajout (ou un QR code vers la fiche, hors démo).

### G. Demande

| Champ | Niv. | Note |
| --- | --- | --- |
| Ce que l'artisan attend : pièce à envoyer, intervention, remplacement, conseil, avoir | O | |
| Urgence ressentie | F | la priorité est calculée de toute façon |
| Commentaire libre | F | |

### H. Calculé (jamais demandé)

N° de SAV, service destinataire, priorité, indication de garantie (composant × date de livraison ×
grille du wiki), alertes internes (réserves hors délai, piste « pose » à vérifier, « n'est pas un
défaut » selon le wiki). Les alertes internes **ne sont pas dites à l'artisan** : elles sont pour le
SAV qui reçoit la fiche.

## 4. Le routage

Deux niveaux, tous deux calculés par le code.

**Niveau 0 — est-ce un SAV ?**

| Cas | Ce que fait LIA |
| --- | --- |
| Défaut à déclarer | parcours complet |
| Question technique (« quelle parclose pour 28 mm ? ») | répond qu'elle se pose dans le chat, propose d'y basculer ; reprend la fiche si l'artisan revient |
| Non-défaut connu du wiki (condensation sur la face extérieure, irisations) | explique, cite la page, propose de clore **sans** SAV ; si l'artisan maintient → fiche « information », P3 |
| Premier geste possible (graissage, contrôle fonctionnel Roto NX) | propose le geste, cite la page ; résolu → fiche « résolu par conseil » (statistique), sinon on continue |
| Commande de pièce hors défaut | ce n'est pas un SAV : renvoi vers l'ADV |

**Niveau 1 — nature → service et priorité**

| Nature | Service | Priorité par défaut |
| --- | --- | --- |
| Casse / dommage transport | Logistique | P2 (P1 si posé et vitrage cassé) |
| Non-conformité, pièce manquante | ADV | P3 (P2 si bloque la pose) |
| Fonctionnement / quincaillerie | SAV quincaillerie | P2 |
| Étanchéité, vitrage | SAV technique | P2 |
| Aspect / surface | Qualité | P3 |
| Motorisation / volet | Fermetures et motorisation | P2 |

**P1** dès que la menuiserie ne ferme pas, que le logement n'est pas hors d'eau ou pas sécurisé, ou
qu'un vitrage cassé est posé : LIA le dit (« je la passe en urgence ») et **change d'ordre** — le
téléphone de rappel et l'adresse passent en premier.

Une demande à plusieurs éléments garde **une fiche par chantier** et une ligne de routage par
élément (deux services peuvent recevoir la même fiche).

## 5. La conduite de l'entretien

### Les phases

```
Ouverture  →  Récit libre  →  Qualification  →  Obligatoires  →  Facultatifs  →  Récap  ⇄  Corrections  →  Validation
 (bonjour)    (tout ce qu'il   (nature, branche,   (dans l'ordre,   (un passage,    (carte)   (à tout moment)   (n° de SAV)
               dit est pris)    élément)            2 max / tour)    groupés)
```

### L'ordre

L'ordre est une **liste dans le code** (une métadonnée `ordre` par champ). Il suit le fil d'un appel
SAV réel : ce qui se passe → sur quoi → est-ce urgent → où → quelle commande → qui rappeler →
photos → ce qu'il attend. Le modèle ne récite pas la liste : le serveur lui dit **quoi demander
maintenant** (un ou deux champs, regroupables : « le nom du client et l'adresse du chantier ? »).

### Revenir sur ce qui manque

- Chaque tour, le serveur recalcule les manquants à partir de la fiche (modèle strict Pydantic +
  règles conditionnelles).
- Un obligatoire non obtenu est **relancé au plus deux fois**, reformulé, puis passe en `inconnu`
  s'il l'admet, ou reste en tête du récapitulatif (« il me manque encore le téléphone »).
- Un facultatif n'est proposé qu'**une fois**, en bloc à la fin (« Si vous avez un contact sur place
  ou des contraintes d'accès, dites-le-moi, sinon on peut finir »).
- Une valeur refusée par la validation (CP à 4 chiffres, téléphone incomplet, date de pose avant la
  livraison, date future) revient au modèle **avec la raison**, il redemande.
- Une valeur `deduit` n'est jamais redemandée pendant l'entretien : elle est soulignée au récap.

### Le naturel

- Vouvoiement, phrases courtes, une reformulation brève de ce qui vient d'être noté **seulement**
  quand c'est utile (adresse, téléphone, à l'oral) — pas de « j'ai bien noté que » à chaque tour.
- Changement de sujet en cours de route : une phrase de réponse si le mini-wiki la porte, sinon
  renvoi au chat ; puis reprise de la fiche là où elle en était.
- Correction à tout moment (« non, c'est au 12, pas au 21 ») : la fiche est corrigée, sans
  recommencer.
- Nouvel élément en cours de route (« et la porte-fenêtre du salon aussi ») : un élément est
  ajouté, son constat est mené après celui en cours.
- Abandon : la fiche reste en brouillon ; au retour, « On reprend la déclaration pour le chantier
  Durand ? ».

## 6. L'architecture PydanticAI

### Deux modèles, une source de vérité

- `FicheSav` (strict) : ce qu'il faut pour valider. Les métadonnées de chaque champ y vivent
  (`json_schema_extra` : niveau, ordre, libellé, question type, `inconnu_admis`) : **la même source**
  sert au calcul des manquants, au formulaire affiché et à la carte du récap.
- `Brouillon` : la même forme, tout optionnel, plus l'état de chaque champ. C'est ce qui est
  persisté et ce que les outils modifient. `manquants(brouillon)` = valider en `FicheSav` + règles
  conditionnelles → liste ordonnée.

Esquisse (pour fixer les idées, pas le code final) :

```python
class Nature(str, Enum):
    TRANSPORT = "transport"; NON_CONFORME = "non_conforme"; MANQUANT = "manquant"
    FONCTIONNEMENT = "fonctionnement"; ETANCHEITE = "etancheite"; VITRAGE = "vitrage"
    ASPECT = "aspect"; MOTORISATION = "motorisation"; AUTRE = "autre"

class ConstatTransport(ConstatBase):
    nature: Literal[Nature.TRANSPORT]
    reserves_sur_bordereau: bool = Champ(niveau="O", ordre=42, question="Des réserves ont été portées sur le bordereau du transporteur ?")
    reserves_confirmees: bool = Champ(niveau="O", ordre=43)

Constat = Annotated[Union[ConstatTransport, ConstatFonctionnement, ...], Field(discriminator="nature")]
```

### L'agent

```python
agent = Agent(
    MistralModel("mistral-small-latest"),
    deps_type=SavDeps,            # brouillon, utilisateur, canal (texte | voix), session DB
    output_type=str,              # la réplique, streamée
    system_prompt=CONSIGNES_SAV + GUIDE_SAV,   # statique → cache de prompt
)
```

L'état du tour n'est **pas** dans le prompt système (il casserait le cache) : il est ajouté au
message de l'artisan, comme la fiche de la question du chat wiki aujourd'hui.

```
===== FICHE SAV (tenue par le serveur) =====
Nature : fonctionnement (élément 1 « cuisine », oscillo-battant)
Rempli : société, contact, client final, ville, description, moment = après mise en service
Inconnu : n° de commande (étiquette demandée)
À demander maintenant : téléphone de rappel ; adresse (rue + CP)
Ne redemande pas ce qui est rempli. Canal : voix → une seule question.
```

### Les outils

| Outil | Rôle | Ce que rend le serveur |
| --- | --- | --- |
| `noter(maj)` | `maj` = un `Brouillon` partiel typé (élément ciblé par son indice) | enregistré / refusé avec raison, puis « à demander maintenant » |
| `inconnu(champs, motif)` | l'artisan ne sait pas ou refuse | la voie de repli s'il y en a une |
| `element(action, ...)` | ajouter / retirer un élément | le nouvel élément et ce qui lui manque |
| `recapituler()` | quand le serveur dit « complet », ou si l'artisan le demande | émet la carte (§ 7) ; rend au modèle le résumé à dire |
| `valider()` | **seulement** après un oui explicite | refusé (`ModelRetry`) tant qu'un obligatoire manque ; sinon n° de SAV |

Le bouton « Valider » de la carte appelle directement une route (`POST /api/sav/{id}/valider`) :
pas besoin du modèle pour un clic.

Un tour typique : l'artisan parle → le modèle appelle `noter` → le serveur valide, fusionne,
recalcule → le modèle écrit sa réplique avec « à demander maintenant » sous les yeux. **Deux appels
Mistral** quand il y a quelque chose à noter, un seul sinon (« oui », « je ne sais pas » suivi
d'une question).

### Flux et persistance

- `agent.iter()` / `run_stream()` traduits dans le format SSE existant (`message`, `etape`,
  `reset`) plus trois événements : `fiche` (l'état après chaque `noter`, pour le panneau qui se
  remplit en direct), `recapitulatif` (la carte), `sav_valide` (n° de SAV).
- Table `demande_sav` : numéro, conversation, utilisateur, statut (`brouillon`, `validee`,
  `abandonnee`, `resolue_conseil`, `information`), brouillon JSON, service(s), priorité, dates.
  Migration `lia_demande_sav`, idempotente comme les deux autres.
- Photos : `media/sav/<numero>/`, une route d'envoi ; nginx a déjà le `client_max_body_size`.
- La conversation garde son `mode` d'écran (`chat` ou `vocal`) ; c'est la `demande_sav` liée qui en
  fait une conversation SAV (pastille dans la liste).

### Point à vérifier en premier (lot 0)

`pydantic-ai-slim[mistral]` tire le SDK `mistralai`, dont les versions récentes demandent un `httpx`
plus récent que le `httpx<0.28` épinglé dans `app/requirements.txt`. À vérifier avant tout ; repli :
PydanticAI avec le fournisseur compatible OpenAI pointé sur l'URL Mistral. Les tests de la boucle
se font **sans Mistral** avec `TestModel` / `FunctionModel` de PydanticAI (appels d'outils scénarisés).

## 7. Le récapitulatif, y compris à l'oral

La carte est construite **par le serveur depuis la fiche**, jamais par le modèle :

```
┌──────────────────────────────────────────────────────────────┐
│ SAV — brouillon                       Priorité P2 · SAV quinc.│
├──────────────────────────────────────────────────────────────┤
│ Demandeur   Menuiserie Lefèvre — Paul Lefèvre — 06 12 34 56 78│
│ Chantier    M. Durand — 12 rue des Lilas, 76000 Rouen          │
│ Commande    inconnue → étiquette à photographier   ⚠ à rapprocher│
│ Livraison   ~ 15/11/2026 (estimée)    Posé le 22/11/2026       │
├──────────────────────────────────────────────────────────────┤
│ 1 · Cuisine — fenêtre oscillo-battante PVC                     │
│     Fonctionnement : frotte en bas à la fermeture              │
│     Tenté : réglage de la paumelle basse, sans effet           │
│     Ferme : oui · Hors d'eau : oui                             │
│     Garantie indicative : ferrure Roto 10 ans (fonctionnement) │
├──────────────────────────────────────────────────────────────┤
│ Attendu     intervention                                       │
│ Photos      0 / 2 attendues            [ Ajouter des photos ]  │
│ À confirmer date de livraison (estimée)                        │
├──────────────────────────────────────────────────────────────┤
│        [ Valider ]   [ Corriger ]   [ Imprimer ]               │
└──────────────────────────────────────────────────────────────┘
```

- **Chat** : la carte s'insère dans le fil ; un panneau latéral « Fiche SAV » se remplit pendant
  l'entretien (champs qui s'allument, obligatoires manquants en orange).
- **Vocal** : l'orbe se réduit, la carte s'affiche à l'écran ; la voix dit trois phrases au plus
  (« J'ai tout. Fenêtre de la cuisine chez M. Durand à Rouen qui frotte en bas, pour une
  intervention, la fiche est à l'écran. Je la valide ? ») et ce qui reste à confirmer. Pendant
  l'entretien, une liste compacte sous l'orbe montre l'avancement.
- **Relecture orale** des seules valeurs qui se transcrivent mal : téléphone (par paires), code
  postal, numéro de commande (chiffre par chiffre), e-mail (« arobase »). `texte_parle` est étendu
  pour ces lectures.
- Après validation : n° de SAV dit et affiché, carte en lecture seule, impression A4 (CSS
  d'impression, comme le débit atelier).

## 8. Le vocal en pratique

- `TourVocal` consomme aujourd'hui un `WikiAnswer` ; il prend un tour générique (n'importe quel
  objet dont `run()` rend les mêmes événements). Deux adaptations : la parole n'attend pas
  « une page chargée » en mode SAV (rien à lire), et la fin de tour est `fin` au lieu de `sources`.
- La phrase d'attente préchauffée existante sert d'accusé de réception pendant `noter`
  (« D'accord, je note. ») : elle masque le deuxième appel.
- Biais de vocabulaire SAV ajouté aux cent termes actuels : crémone, gâche, paumelle, compas,
  oscillo-battant, galandage, parclose, rejet d'eau, appui, dormant, ouvrant, tapée, drainage,
  bordereau, réserves, intercalaire, BSO…
- Une question à la fois, et la consigne vocale « pas de liste » reste.

## 9. Le mini-wiki SAV (CAG)

Un fichier `app/prompts/sav_guide.md` d'environ **5 000 tokens**, dans le prompt permanent, en
cache. Chaque ligne factuelle porte le chemin de la page du wiki d'où elle vient : le guide
condense, il n'invente pas.

| Rubrique | Matière disponible dans le wiki |
| --- | --- |
| Garanties par composant | `/garanties/garanties-par-composant.md` (structure 15 ans, vitrage 10, ferrure Roto 10 sur le fonctionnement, autre ferrure 2, motorisation 7, volet roulant 5, laquages ; avec **CTR-03 / CTR-09 / CTR-16** ouvertes) |
| Réserves et réclamations | `/garanties/conditions-generales-de-vente-soprofen.md` (réserves sur le bordereau, confirmées sous 48 h ; réclamation spécifique sous 8 jours) — **ce sont les CGV SOPROFEN** ; celles de PROFERM ne sont pas dans le wiki |
| Ce qui n'est pas un défaut | `/entretien/usage-nettoyage-entretien-menuiseries-profine.md` (condensation extérieure, irisations, condensation intérieure) |
| Premiers gestes ferrure | `/procedures/maintenance-ferrure-roto-nx.md` (contrôle fonctionnel, points à graisser, remise en état) |
| Photos à demander par nature | à rédiger (pratique SAV, pas dans le wiki) |
| Vocabulaire de chantier → nature | à rédiger (« ça force », « ça pisse en bas », « la poignée tourne dans le vide »…) |
| Services, priorités, délais de rappel | à rédiger (décision PROFERM, inventée pour la démo et dite comme telle) |

Ce qui est « à rédiger » doit être relu par le SAV PROFERM avant d'être montré comme vrai.

## 10. Les cas de démonstration

Chaque cas = un message d'ouverture, une personnalité d'artisan, une fiche attendue (golden) et un
comportement attendu. Tous jouables au clavier et à la voix.

| # | Cas | Ce qu'il éprouve | Attendu |
| --- | --- | --- | --- |
| 1 | Vitrage cassé à la livraison, réserves faites | branche transport complète | Logistique, P2, photos obligatoires |
| 2 | Vitrage cassé découvert 5 jours après, aucune réserve | alerte interne « hors délai », pas de jugement à l'artisan | Logistique, fiche validée, alerte sur la fiche |
| 3 | Oscillo-battant qui frotte en bas après la pose | premier geste proposé ; « déjà fait » → on continue | SAV quincaillerie, P2, réglage tenté renseigné |
| 4 | Eau au bas d'une porte-fenêtre par pluie battante | questions de pose et de drainage | SAV technique, P2, piste « pose » en alerte interne |
| 5 | Mauvais coloris / cote fausse | commandé vs reçu, cote mesurée | ADV, n° de commande exigé (ou repli) |
| 6 | Poignée et cache-paumelles manquants | chemin court : très peu de champs | ADV, P3, en 3-4 tours |
| 7 | Volet roulant motorisé qui ne répond plus | alimentation, bips, commande | Motorisation, P2 |
| 8 | Buée sur la face extérieure d'un triple vitrage | non-défaut expliqué avec la page | clôture sans SAV, ou fiche « information » si l'artisan insiste |
| 9 | Porte d'entrée qui ne verrouille plus, client parti en vacances demain | P1 annoncé, ordre changé | téléphone et adresse demandés en premier |
| 10 | Trois éléments, deux natures, un chantier | boucle par élément | une fiche, deux services |
| 11 | Tout dans le premier message (10 champs) | extraction massive, zéro redemande | fiche complète en 2 tours |
| 12 | Pas de n° de commande | voie de repli étiquette / client + date | « à rapprocher » |
| 13 | Correction au récap (« c'est au 12 ») | correction sans repartir de zéro | nouvelle carte |
| 14 | Question technique au milieu | parenthèse bornée, renvoi au chat | reprise au bon champ |
| 15 | Abandon puis retour le lendemain | brouillon repris | même fiche |
| 16 | Dictée vocale d'un téléphone et d'une adresse, bruit de chantier | relecture, correction orale | valeurs justes |

### Ce qu'on mesure

- tours pour une fiche complète (cible : ≤ 8, ≤ 4 pour le cas 6, ≤ 2 pour le cas 11) ;
- **champs redemandés à tort : 0** ; **valeurs inventées : 0** (toute valeur `dit` doit se
  retrouver dans les paroles de l'artisan — contrôle simple par le code sur les champs texte et
  chiffres) ;
- fiche finale = golden, champ par champ ; routage et priorité exacts ;
- latence : premier son après la fin de parole (cible < 2 s), coût par fiche.

Les règles (manquants, ordre, routage, priorité, garantie, validations) se testent en pytest sans
modèle ; la boucle se teste avec `FunctionModel` ; le vrai Mistral **un cas à la fois, sur accord**.

## 11. Lots

| Lot | Contenu | Sortie |
| --- | --- | --- |
| 0 | PydanticAI + Mistral dans l'image (conflit `httpx`), squelette d'agent, un tour réel mesuré | décision fournisseur, latence d'un tour |
| 1 | `FicheSav`, `Brouillon`, métadonnées, `manquants`, routage, priorité, garantie, validations | tests pytest sans modèle |
| 2 | `sav_guide.md` (sources wiki) + `sav_consignes.md` (+ variante voix) | ~5 k tokens, relu |
| 3 | Agent, outils, SSE, table `demande_sav`, migration, routes | tour SAV texte de bout en bout |
| 4 | Chat : entrée « Déclarer un SAV », panneau fiche en direct, carte, photos, impression | démo texte |
| 5 | Vocal : tour générique, relectures orales, biais SAV, carte à l'écran | démo voix |
| 6 | Banc des 16 cas : golden, `FunctionModel`, puis passes réelles sur accord | rapport |

Hors démo : envoi de la fiche (e-mail, ERP, PDF), QR code photos, statistiques des natures,
bascule proposée depuis le chat wiki quand l'artisan décrit une panne (une pastille, jamais une
bascule automatique — leçon de l'arbre SAV de juillet).

## 12. À trancher avant de coder

1. **Interlocuteur** : l'artisan poseur seul (proposé), ou aussi un particulier ?
2. **Une fiche par chantier** avec lignes par élément (proposé), ou une fiche par élément ?
3. **Réserves 48 h** : on affiche la règle des CGV SOPROFEN pour la démo, ou on fournit les CGV
   PROFERM ?
4. **Services, priorités, délais de rappel** : on invente un jeu plausible pour la démo (proposé,
   dit comme tel), ou PROFERM fournit le sien ?
5. **Où va la fiche validée** : une liste dans l'administration suffit pour la démo (proposé) ?
6. **Entrée** : bouton « Déclarer un SAV » dans le chat et le vocal (proposé), la phrase « j'ai un
   SAV » suffit-elle aussi ?
