"""Build the French copy of the research-contributions presentation.

    python scripts/make_contributions_pptx_fr.py

Reuses the layout helpers, palette and assets of make_contributions_pptx.py and
writes presentation/ForFire_Research_Contributions_FR.pptx (21 slides). Numbers
are identical to the English deck; only the language changes (French decimal
comma, space thousands separator, space before %).
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import make_contributions_pptx as en
from make_contributions_pptx import (  # noqa: E402
    AMBER, ASSETS, BG, DEEP, FAINT, LIGHT, LIGHT2, LINE, LINE2, MID, MONO, MUTED,
    PALE, PRIMARY, ROOT, SANS, SERIF, TEXT, WHITE, add_card, add_rect, add_table,
    add_text, conclusion_bar, new_slide, px,
)
from pptx import Presentation  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN  # noqa: E402

OUT = ROOT / "presentation" / "ForFire_Research_Contributions_FR.pptx"
TOTAL_PAGES = en.TOTAL_PAGES
WARNINGS = en.WARNINGS

FOOTER = ("Projet de recherche ForFire  ·  Rapports structurés feu et fumée  ·  Jeu de test D-Fire, n = 3 130")


def content_slide(prs, kicker, title, page):
    slide = new_slide(prs)
    add_text(slide, 60, 40, 1000, 20,
             [{"text": kicker, "size": 13, "bold": True, "color": PRIMARY, "line": 1.0}], name="kicker")
    add_text(slide, 60, 62, 1160, 48,
             [{"text": title, "size": 32, "bold": True, "color": TEXT, "line": 1.08}], name=f"title p{page}")
    add_rect(slide, 60, 122, 1160, 1, fill=LINE)
    add_text(slide, 60, 678, 800, 18,
             [{"text": FOOTER, "size": 12, "color": FAINT, "line": 1.0}], name="footer")
    add_text(slide, 1060, 678, 160, 18,
             [{"text": f"{page:02d} / {TOTAL_PAGES}", "size": 12, "bold": True, "color": PRIMARY, "line": 1.0,
               "align": PP_ALIGN.RIGHT}], name="pagenum")
    return slide


def section_slide(prs, number, title, bullets, page):
    slide = new_slide(prs, bg=DEEP)
    add_text(slide, 60, 100, 400, 240,
             [{"text": number, "size": 190, "bold": True, "color": MID, "line": 0.95}], name="section number")
    add_text(slide, 60, 360, 1100, 60,
             [{"text": title, "size": 42, "bold": True, "color": WHITE, "line": 1.1}], name="section title")
    add_rect(slide, 60, 438, 80, 3, fill=MID)
    paras = [{"text": b, "size": 18, "color": PALE, "line": 1.45, "after": 6} for b in bullets]
    add_text(slide, 60, 468, 1080, 160, paras, name="section bullets")
    add_text(slide, 1060, 678, 160, 18,
             [{"text": f"{page:02d} / {TOTAL_PAGES}", "size": 12, "bold": True, "color": PALE, "line": 1.0,
               "align": PP_ALIGN.RIGHT}], name="pagenum")
    return slide


# ------------------------------------------------------------------ slides
def slide_01_cover(prs):
    s = new_slide(prs)
    add_rect(s, 0, 0, 1280, 10, fill=PRIMARY)
    add_text(s, 60, 92, 900, 22,
             [{"text": "CONTRIBUTIONS DE RECHERCHE  ·  DÉCEMBRE 2026", "size": 13.5, "bold": True,
               "color": PRIMARY, "line": 1.0}])
    add_text(s, 60, 128, 860, 210, [
        {"text": "Interprétation structurée des scènes de feu et de fumée avec un modèle vision-langage 2B",
         "size": 46, "bold": True, "color": DEEP, "font": SERIF, "line": 1.12},
    ], name="cover title")
    add_text(s, 60, 352, 820, 80, [
        {"text": "Ce que le projet établit : une recette économe en paramètres, six contributions appuyées par des "
                 "preuves et les limites mesurées sur D-Fire.", "size": 19, "color": MUTED, "line": 1.35},
    ], name="cover subtitle")
    add_rect(s, 60, 448, 800, 1, fill=LINE)
    add_text(s, 60, 468, 800, 24,
             [{"text": "Projet ForFire   ·   Benchmark D-Fire   ·   Qwen3-VL-2B-Instruct + LoRA r = 8   ·   Décembre 2026",
               "size": 13.5, "color": MUTED, "line": 1.0}], name="cover info")

    add_card(s, 940, 126, 280, 372, fill=LIGHT, line=LINE)
    stats = [
        ("0,933", "précision de scène", "vision+langage LoRA, n = 3 130"),
        ("98,7 %", "sorties valides au schéma", "vs 53,9 % pour le modèle de base"),
        ("11,9 M", "paramètres entraînables", "LoRA r = 8 sur un modèle 2B 4 bits"),
    ]
    for i, (v, lab, sub) in enumerate(stats):
        yy = 150 + i * 118
        add_text(s, 966, yy, 230, 54, [{"text": v, "size": 44, "bold": True, "color": PRIMARY, "line": 1.0}])
        add_text(s, 966, yy + 54, 230, 22, [{"text": lab, "size": 15.5, "bold": True, "color": TEXT, "line": 1.1}])
        add_text(s, 966, yy + 78, 230, 22, [{"text": sub, "size": 12.5, "color": MUTED, "line": 1.15}])
        if i < 2:
            add_rect(s, 966, yy + 106, 228, 1, fill=LINE)

    add_text(s, 60, 620, 1160, 44, [
        {"text": "Les sorties du modèle sont des prédictions qui exigent une vérification humaine. Prototype de "
                 "recherche, pas un système certifié de sécurité.",
         "size": 13, "color": FAINT, "line": 1.3},
    ], name="cover disclaimer")


def slide_02_contents(prs):
    s = content_slide(prs, "SOMMAIRE", "Ce que couvre cette présentation", 2)
    items = [
        ("01", "Problème, données et protocole",
         "Quelle est la tâche, ce que l'audit de D-Fire a révélé, et pourquoi chaque comparaison est appariée sur les mêmes images.",
         "Diapos 3–5"),
        ("02", "Méthode et résultat principal",
         "QLoRA sur Qwen3-VL-2B, le tableau principal de test et le profil d'erreurs du meilleur modèle.",
         "Diapos 6–9"),
        ("03", "Six contributions étayées",
         "C1–C6 : chaque affirmation avec ses chiffres, ses tableaux comparatifs et ses statistiques appariées.",
         "Diapos 10–17"),
        ("04", "Limites, robustesse et étapes suivantes",
         "Le programme de corrections : ce qui a été exécuté, ce qui a changé et ce qui reste ouvert.",
         "Diapos 18–21"),
    ]
    for i, (num, title, desc, rng) in enumerate(items):
        y = 152 + i * 108
        add_text(s, 60, y, 80, 54, [{"text": num, "size": 42, "bold": True, "color": PRIMARY, "line": 1.0}])
        add_text(s, 160, y - 2, 720, 32, [{"text": title, "size": 23, "bold": True, "color": TEXT, "line": 1.1}])
        add_text(s, 160, y + 32, 780, 50, [{"text": desc, "size": 14.5, "color": MUTED, "line": 1.22}])
        add_text(s, 960, y + 4, 260, 22, [{"text": rng, "size": 13.5, "bold": True, "color": FAINT,
                                            "align": PP_ALIGN.RIGHT, "line": 1.0}])
        if i < 3:
            add_rect(s, 60, y + 90, 1160, 1, fill=LINE2)
    conclusion_bar(s, 592, "Affirmation centrale : un modèle 2B à 11,9 M de paramètres entraînables atteint 0,933 de "
                           "précision de scène et 98,7 % de rapports structurés valides — le feu seul et la localisation "
                           "des boîtes restent ouverts.")


def slide_03_section(prs):
    section_slide(prs, "01", "Problème, données et protocole d'évaluation", [
        "Une image de caméra doit devenir un rapport structuré : drapeaux de présence, boîtes et étiquette de scène",
        "Audit D-Fire : deux partitions contradictoires, événements répétés et images quasi dupliquées",
        "Tous les modèles sont comparés sur les mêmes 3 130 enregistrements avec des statistiques appariées",
    ], 3)


def slide_04_task(prs):
    s = content_slide(prs, "01  ·  PROBLÈME", "D'une image à un rapport structuré et vérifiable", 4)
    add_text(s, 60, 150, 560, 360, [
        {"text": "Les réseaux de caméras produisent bien plus d'images que les opérateurs ne peuvent en examiner. Un "
                 "détecteur qui alerte sur du brouillard, de la vapeur ou un coucher de soleil est vite ignoré ; la "
                 "sortie utile n'est donc pas seulement une boîte, mais une description qu'un opérateur ou un système "
                 "aval peut vérifier : y a-t-il du feu, de la fumée, où, et de quel type de scène s'agit-il ?",
         "size": 16, "color": TEXT, "line": 1.38, "after": 14},
        {"text": "Le projet demande si un petit modèle vision-langage ouvert — Qwen3-VL-2B-Instruct, adapté par "
                 "ajustement fin de rang faible sur un seul ordinateur portable grand public — peut produire ce rapport "
                 "en une seule passe, et comment il se compare à un détecteur classique entraîné sur les mêmes données.",
         "size": 16, "color": TEXT, "line": 1.38},
    ], name="task text")

    add_card(s, 650, 150, 570, 250, fill=LIGHT2, line=LINE)
    add_text(s, 670, 162, 530, 24, [{"text": "Schéma de sortie — un objet JSON par image", "size": 15, "bold": True,
                                       "color": PRIMARY, "line": 1.0}])
    code = ("{\n"
            "  \"fire_detected\": true,\n"
            "  \"smoke_detected\": true,\n"
            "  \"objects\": [\n"
            "    {\"class\": \"fire\",  \"bbox_xywh_normalized\": [x, y, w, h]},\n"
            "    {\"class\": \"smoke\", \"bbox_xywh_normalized\": [x, y, w, h]}\n"
            "  ],\n"
            "  \"scene_label\": \"fire_and_smoke\"\n"
            "}")
    add_text(s, 670, 192, 530, 196, [{"text": code, "size": 13.5, "color": TEXT, "font": MONO, "line": 1.3}],
             name="schema code")

    classes = [("fire_only", "144"), ("smoke_only", "943"), ("fire_and_smoke", "582"), ("neither", "1 461")]
    for i, (name, sup) in enumerate(classes):
        x = 650 + i * 144
        add_card(s, x, 418, 134, 74, fill=WHITE, line=LINE)
        add_text(s, x + 12, 428, 112, 22, [{"text": name, "size": 13.5, "bold": True, "color": TEXT, "line": 1.0}])
        add_text(s, x + 12, 454, 112, 24, [{"text": sup + " images", "size": 13, "color": MUTED, "line": 1.0}])
    add_text(s, 650, 502, 570, 22, [{"text": "Classes de scène et effectifs dans les 3 130 enregistrements de test évalués.",
                                       "size": 12.5, "color": FAINT, "line": 1.1}])
    conclusion_bar(s, 592, "Un modèle, une passe : drapeaux de présence, boîtes et étiquette de scène dans un texte "
                           "analysable par logiciel — évalué sur 3 130 images réservées.")


def slide_05_audit(prs):
    s = content_slide(prs, "01  ·  AUDIT DES DONNÉES", "L'audit de D-Fire — et une évaluation rendue honnête", 5)
    kpis = [
        ("21 527", "images dans la copie D-Fire", "294 exclues ; 21 233 utilisables"),
        ("3 130", "enregistrements de test évalués", "98 des 3 228 dépassent 2 048 jetons"),
        ("537 / 673", "événements multi-partitions", "structure dossiers ; 0 avec la liste"),
        ("2 141", "images de test sans fuite", "aucune image train/val à dHash ≤ 1"),
    ]
    for i, (v, lab, sub) in enumerate(kpis):
        x = 60 + i * 294
        add_card(s, x, 146, 278, 96, fill=LIGHT2, line=LINE)
        add_text(s, x + 14, 154, 250, 40, [{"text": v, "size": 30, "bold": True, "color": PRIMARY, "line": 1.0}])
        add_text(s, x + 14, 194, 250, 20, [{"text": lab, "size": 13.5, "bold": True, "color": TEXT, "line": 1.0}])
        add_text(s, x + 14, 214, 250, 22, [{"text": sub, "size": 11, "color": MUTED, "line": 1.12}])

    rows = [
        ["Élément", "Valeur"],
        ["Images dans la copie", "21 527"],
        ["Utilisables après contrôle", "21 233 (294 exclues)"],
        ["Entraînement / validation / test", "14 843 / 3 162 / 3 228"],
        ["Enregistrements de test évalués", "3 130"],
        ["Sous-ensemble de test sans fuite", "2 141"],
        ["Événements multi-partitions", "537 dossiers vs 0 liste"],
        ["Groupes de doublons exacts", "0"],
    ]
    add_table(s, 60, 264, [330, 320], rows, row_h=36, header_h=38, font=16, header_font=15.5,
              aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT], name="audit table")

    add_card(s, 740, 264, 480, 270, fill=WHITE, line=LINE)
    add_text(s, 760, 276, 440, 26, [{"text": "Deux partitions contradictoires", "size": 18, "bold": True,
                                       "color": PRIMARY, "line": 1.0}])
    add_text(s, 760, 308, 440, 96, [
        {"text": "Les dossiers et les listes sont en désaccord : avec les dossiers, 537 des 673 événements apparaissent "
                 "dans plusieurs partitions ; la partition par listes garde chaque événement dans une seule partition et "
                 "est donc utilisée.", "size": 13.5, "color": TEXT, "line": 1.34},
    ], name="audit card text 1")
    add_rect(s, 760, 412, 440, 1, fill=LINE2)
    add_text(s, 760, 424, 440, 96, [
        {"text": "Les caméras fixes répètent des images entre événements : 1 636 images de test ont un quasi-doublon "
                 "inter-partitions à dHash ≤ 5 ; le sous-ensemble sans fuite ne garde que les images de test sans image "
                 "train/val à distance ≤ 1.", "size": 13.5, "color": TEXT, "line": 1.34},
    ], name="audit card text 2")
    conclusion_bar(s, 592, "La partition sensible aux événements supprime un chemin de fuite connu avant tout "
                           "entraînement ; le sous-ensemble sans fuite mesure ensuite ce qu'il en reste.")


def slide_06_section(prs):
    section_slide(prs, "02", "Méthode et résultat principal", [
        "QLoRA sur un modèle 2B : 8,7 M de paramètres entraînables en langage seul, 11,9 M avec la tour de vision",
        "Tableau principal : précision de scène 0,438 → 0,933 avec 98,7 % de validité de schéma",
        "Là où il erre encore : scènes de feu seul, localisation des boîtes et latence par image",
    ], 6)


def slide_07_method(prs):
    s = content_slide(prs, "02  ·  MÉTHODE", "QLoRA sur un modèle 2B : une recette compacte et reproductible", 7)
    s.shapes.add_picture(str(ASSETS / "fig_architecture.png"), px(60), px(150), width=px(620), height=px(337))
    add_text(s, 60, 496, 620, 36, [{"text": "Données → Qwen3-VL-2B (4 bits) → LoRA r = 8 sur le langage, en option la "
                                            "tour de vision → rapport JSON.", "size": 12.5, "color": FAINT, "line": 1.25}])
    rows = [
        ["Paramètre", "Valeur"],
        ["Modèle de base", "Qwen3-VL-2B-Instruct, quantifié 4 bits"],
        ["Adaptation", "LoRA r = 8, alpha = 16, toutes couches linéaires"],
        ["Paramètres entraînables", "8,72 M langage seul ; 11,86 M vision+langage (3,15 M vision, 192 tenseurs)"],
        ["Données et planning", "1 époque, 1 837 pas, 14 696 exemples, lr 2e-4, graine 3407"],
        ["Matériel", "RTX 5070 Laptop, 8,55 Go ; pic alloué 5,08 Go"],
        ["Temps d'entraînement", "107 min langage seul ; 163–165 min vision+langage (2 graines ; voir diapo 19)"],
    ]
    add_table(s, 720, 150, [140, 370], rows, row_h=48, header_h=40, font=14.5, header_font=14.5,
              aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT], name="method table")
    add_card(s, 60, 540, 1160, 40, fill=LIGHT2, line=LINE)
    add_text(s, 76, 540, 1128, 40, [{"text": "Protocole : chaque modèle voit les mêmes 3 130 enregistrements de test et la "
                                              "même consigne ; les boîtes sont appariées une à une à IoU 0,5 ; les "
                                              "intervalles sont des bootstrap 95 % sur les images.",
                                       "size": 13.5, "color": MUTED, "line": 1.15}], anchor=MSO_ANCHOR.MIDDLE)
    conclusion_bar(s, 592, "Un adaptateur de 11,9 M de paramètres — 0,6 % du modèle de base — transforme un VLM "
                           "généraliste en rapporteur feu/fumée valide au schéma sur un seul GPU portable de 8 Go.")


def slide_08_main(prs):
    s = content_slide(prs, "02  ·  RÉSULTAT PRINCIPAL", "Résultats principaux sur le jeu de test de 3 130 images", 8)
    rows = [
        ["Modèle", "Précision de scène (IC 95 %)", "Macro-F1 (IC 95 %)", "Rappel feu", "Rappel fumée",
         "Boîtes feu P/R @0,5", "Schéma valide"],
        ["Base (zéro-shot)", "0,438 [0,421, 0,456]", "0,291 [0,273, 0,308]", "0,135", "0,108", "0,006 / 0,001", "53,9 %"],
        ["LoRA langage r8", "0,892 [0,881, 0,903]", "0,824 [0,802, 0,845]", "0,905", "0,887", "0,461 / 0,365", "97,9 %"],
        ["LoRA vision+langage", "0,933 [0,924, 0,941]", "0,882 [0,862, 0,899]", "0,924", "0,940", "0,619 / 0,513", "98,7 %"],
        ["YOLO26n (seuil 0,15)", "0,927 [0,917, 0,936]", "0,867 [0,847, 0,886]", "0,950", "0,951", "0,541 / 0,721",
         "pas de texte"],
    ]
    add_table(s, 60, 148, [210, 200, 200, 105, 115, 180, 150], rows, row_h=46, header_h=48, font=15.5,
              header_font=14.5, highlight_rows=(3,), bold_rows=(3,), name="main table")
    add_text(s, 60, 392, 1160, 20, [{"text": "Boîtes appariées à IoU 0,5, pas mAP. YOLO26n : seuil réglé sur la validation (0,15) ; "
                                             "à 0,25 il atteint 0,924.", "size": 12.5, "color": FAINT, "line": 1.1}])
    cards = [
        ("+49,5 pp", "sur le modèle zéro-shot", "Apparié +0,4949 [0,477, 0,513] ; p ≈ 0"),
        ("+4,15 pp", "en adaptant la tour de vision", "Apparié +0,0415 [0,032, 0,051], p = 8,8e-18"),
        ("98,7 %", "sorties valides au schéma", "53,9 % zéro-shot ; classes hallucinées 600 → 90"),
    ]
    for i, (v, lab, sub) in enumerate(cards):
        x = 60 + i * 392
        add_card(s, x, 428, 376, 128, fill=LIGHT2, line=LINE)
        add_text(s, x + 18, 438, 340, 50, [{"text": v, "size": 38, "bold": True, "color": PRIMARY, "line": 1.0}])
        add_text(s, x + 18, 490, 340, 22, [{"text": lab, "size": 15, "bold": True, "color": TEXT, "line": 1.0}])
        add_text(s, x + 18, 514, 340, 34, [{"text": sub, "size": 12.5, "color": MUTED, "line": 1.2}])
    conclusion_bar(s, 592, "L'ajustement fonctionne, et la tour de vision apporte les 4 derniers points ; le détecteur "
                           "est un concurrent sérieux en précision mais ne produit aucun texte structuré.")


def slide_09_errors(prs):
    s = content_slide(prs, "02  ·  PROFIL D'ERREURS", "Où le meilleur modèle échoue encore", 9)
    s.shapes.add_picture(str(ASSETS / "fig_scene_results.png"), px(60), px(150), width=px(640), height=px(284))
    add_text(s, 60, 440, 640, 36, [{"text": "Matrice de confusion (gauche) et précision/rappel des boîtes appariées à "
                                            "IoU 0,5 (droite), modèle vision+langage, n = 3 130.", "size": 12.5,
                                     "color": FAINT, "line": 1.2}])
    add_card(s, 60, 482, 640, 86, fill=LIGHT2, line=LINE)
    add_text(s, 78, 492, 606, 68, [{"text": "Le feu seul : 144 des 3 130 images (4,6 %) mais la classe la plus faible, "
                                            "53 manquées. Le modèle invente rarement une scène — rappel « neither » 0,989.",
                                     "size": 14.5, "color": TEXT, "line": 1.3}])
    rows = [
        ["Classe de scène", "Effectif", "Rappel", "F1"],
        ["fire_only", "144", "0,632", "0,719"],
        ["smoke_only", "943", "0,911", "0,934"],
        ["fire_and_smoke", "582", "0,904", "0,895"],
        ["neither", "1 461", "0,989", "0,979"],
    ]
    add_table(s, 730, 150, [190, 110, 100, 90], rows, row_h=40, header_h=40, font=15.5, header_font=15,
              highlight_rows=(1,), bold_rows=(1,), name="per-class table")
    add_text(s, 730, 362, 490, 160, [
        {"text": "Boîtes : précision / rappel feu 0,62 / 0,51, fumée 0,79 / 0,71 à IoU 0,5. Le modèle émet des "
                 "coordonnées décimales, pas des scores de confiance : pas de mAP possible.",
         "size": 14, "color": TEXT, "line": 1.32, "after": 8},
        {"text": "Latence : médiane 5,87 s et 95e centile 18,7 s par image sur une sonde de 40 images en mode image "
                 "unique (10,3 jetons/s, pic mémoire de génération 2,82 Go).",
         "size": 14, "color": TEXT, "line": 1.32},
    ], name="errors right text")
    conclusion_bar(s, 592, "Les étiquettes de scène sont presque résolues sauf le feu seul (rappel 0,632) ; la "
                           "localisation des boîtes et la latence par image restent les lacunes.")


def slide_10_section(prs):
    section_slide(prs, "03", "Six contributions étayées par des preuves", [
        "C1 recette de rapports valides au schéma  ·  C2 adaptation de la tour de vision  ·  C3 face-à-face avec le détecteur",
        "C4 audit des fuites entre partitions  ·  C5 plancher de bruit (graines et décodage)  ·  C6 limites pratiques",
        "Chaque affirmation ci-dessous est liée à un fichier de métriques sauvegardé et à une comparaison appariée",
    ], 10)


def slide_11_overview(prs):
    s = content_slide(prs, "03  ·  VUE D'ENSEMBLE", "Six contributions, de la plus solide à la plus préliminaire", 11)
    rows = [
        ["#", "Contribution", "Preuve clé (jeu de test)", "Statut"],
        ["C1", "Recette compacte et reproductible : un VLM 2B, rapporteur structuré valide au schéma sur 8 Go",
         "Base 0,438 → 0,933 de précision ; schémas valides 53,9 % → 98,7 % ; 11,9 M de paramètres entraînables",
         "Résultat central"],
        ["C2", "Adapter la tour de vision est le plus grand gain après l'ajustement lui-même",
         "+4,15 pp de précision, +5,77 pp de macro-F1, +13,9 pp de rappel feu seul ; p apparié = 8,8e-18", "Étayé"],
        ["C3", "Face-à-face avec un YOLO26n ajusté sur les mêmes 3 130 enregistrements",
         "Scène 0,933 vs 0,924 à 0,25, 0,927 à 0,15 (n.s.) ; détecteur ≈330× plus rapide, F1 boîtes 0,62 vs 0,56",
         "Comparaison"],
        ["C4", "Les fuites entre partitions dans D-Fire sont réelles mais modestes",
         "537/673 événements chevauchent les partitions avec les dossiers ; gonflement ≈ 1,3 pp ; écart non vu n.s.",
         "Prudence"],
        ["C5", "Un plancher de bruit honnête pour l'évaluation des VLM",
         "3 graines : 0,927 ± 0,011 ; graine 2025 −1,92 pp ; le décodage glouton inverse ~4–6 % des étiquettes",
         "Rigueur"],
        ["C6", "Limites pratiques cartographiées",
         "512 px coûte −2,4 pp de précision et −11,8 pp de rappel feu seul ; rappel feu seul 0,632 ; 5,9 s/image",
         "Limites"],
    ]
    add_table(s, 60, 148, [52, 400, 560, 148], rows, row_h=60, header_h=40, font=14, header_font=14,
              aligns=[PP_ALIGN.CENTER, PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.CENTER], first_col_bold=True,
              name="contributions table")
    conclusion_bar(s, 592, "Chaque affirmation est liée à un fichier de métriques sauvegardé ; aucune ne repose sur un "
                           "chiffre isolé sans intervalle apparié ou réserve explicite.")


def slide_12_c1(prs):
    s = content_slide(prs, "03  ·  CONTRIBUTION C1", "C1 — Le format explique l'essentiel de l'écart, pas tout", 12)
    add_text(s, 60, 150, 490, 400, [
        {"text": "Le modèle zéro-shot échoue rarement à produire du JSON (98,4 % se parse), mais seulement 53,9 % de "
                 "ses réponses respectent le schéma : types de champs erronés, boîtes manquantes, classes hors "
                 "{fire, smoke}. Les compter comme fausses donne 0,438 de précision de scène.",
         "size": 15.5, "color": TEXT, "line": 1.36, "after": 12},
        {"text": "Restreindre la comparaison aux images où les deux modèles ont produit une réponse valide isole la "
                 "perception : le modèle de base a raison sur 0,816 de ces images, le modèle adapté sur 0,968 — soit "
                 "un gain apparié de +0,152 [0,134, 0,171], McNemar exact p = 1,2e-61 (n = 1 680).",
         "size": 15.5, "color": TEXT, "line": 1.36, "after": 12},
        {"text": "L'ajustement fin corrige d'abord le format, ensuite la compréhension de scène ; la tour de vision "
                 "ajoute encore +4,15 pp par rapport à l'adaptateur langage seul.",
         "size": 15.5, "color": TEXT, "line": 1.36},
    ], name="c1 text")
    rows = [
        ["Modèle", "Schéma valide", "Préc. (toutes)", "Préc. (valides)", "F1 (valides)"],
        ["Base (zéro-shot)", "53,9 %", "0,438", "0,813", "0,456"],
        ["LoRA langage", "97,8 %", "0,892", "0,912", "0,839"],
        ["LoRA vision+langage", "98,7 %", "0,933", "0,945", "0,892"],
        ["Détecteur YOLO26n", "100 %", "0,924", "0,924", "0,864"],
    ]
    add_table(s, 580, 150, [220, 130, 100, 110, 100], rows, row_h=42, header_h=42, font=15, header_font=14,
              highlight_rows=(3,), bold_rows=(3,), name="valid-only table")
    add_card(s, 580, 392, 300, 130, fill=LIGHT2, line=LINE)
    add_text(s, 596, 404, 270, 26, [{"text": "Gain sur valides", "size": 14, "bold": True, "color": MUTED, "line": 1.0}])
    add_text(s, 596, 432, 270, 46, [{"text": "+0,152", "size": 38, "bold": True, "color": PRIMARY, "line": 1.0}])
    add_text(s, 596, 482, 270, 34, [{"text": "[0,134, 0,171], p = 1,2e-61, n = 1 680", "size": 12.5, "color": MUTED,
                                       "line": 1.15}])
    add_card(s, 900, 392, 320, 130, fill=LIGHT2, line=LINE)
    add_text(s, 916, 404, 290, 26, [{"text": "Images à classe hallucinée", "size": 14, "bold": True, "color": MUTED,
                                       "line": 1.0}])
    add_text(s, 916, 432, 290, 46, [{"text": "600 → 90", "size": 34, "bold": True, "color": PRIMARY, "line": 1.0}])
    add_text(s, 916, 482, 290, 34, [{"text": "base → vision+langage ; échecs de schéma 1 443 → 40", "size": 12.5,
                                       "color": MUTED, "line": 1.15}])
    conclusion_bar(s, 592, "Le modèle non adapté est un faible modèle de perception, pas seulement un mauvais "
                           "formateur de texte ; le modèle final est en avance sur les deux plans.")


def slide_13_c2(prs):
    s = content_slide(prs, "03  ·  CONTRIBUTION C2", "C2 — La tour de vision, plus grand gain après l'ajustement", 13)
    kpis = [
        ("+4,15 pp", "précision de scène", "0,892 → 0,933"),
        ("+5,77 pp", "macro-F1", "0,824 → 0,882"),
        ("+13,9 pp", "rappel feu seul", "0,493 → 0,632"),
        ("8,8e-18", "p de McNemar", "apparié +0,0415 [0,032, 0,051]"),
    ]
    for i, (v, lab, sub) in enumerate(kpis):
        x = 60 + i * 294
        add_card(s, x, 146, 278, 92, fill=LIGHT2, line=LINE)
        add_text(s, x + 14, 152, 250, 42, [{"text": v, "size": 32, "bold": True, "color": PRIMARY, "line": 1.0}])
        add_text(s, x + 14, 194, 250, 20, [{"text": lab, "size": 13.5, "bold": True, "color": TEXT, "line": 1.0}])
        add_text(s, x + 14, 214, 250, 20, [{"text": sub, "size": 11.5, "color": MUTED, "line": 1.0}])

    rows = [
        ["Métrique", "LoRA langage", "LoRA vision+langage", "Écart"],
        ["Précision de scène", "0,892", "0,933", "+4,15 pp"],
        ["Macro-F1", "0,824", "0,882", "+5,77 pp"],
        ["Rappel feu seul", "0,493", "0,632", "+13,9 pp"],
        ["Boîtes feu P/R @0,5", "0,461 / 0,365", "0,619 / 0,513", "+0,16 / +0,15"],
        ["Boîtes fumée P/R @0,5", "0,715 / 0,619", "0,792 / 0,709", "+0,08 / +0,09"],
        ["Sorties valides au schéma", "97,8 %", "98,7 %", "+0,9 pp"],
        ["Paramètres entraînables", "8,72 M", "11,86 M", "+3,15 M vision"],
    ]
    add_table(s, 60, 258, [230, 170, 190, 160], rows, row_h=38, header_h=40, font=14.5, header_font=14,
              name="c2 table")
    add_card(s, 830, 258, 390, 304, fill=WHITE, line=LINE)
    add_text(s, 850, 270, 350, 26, [{"text": "Pourquoi c'est important", "size": 18, "bold": True, "color": PRIMARY,
                                       "line": 1.0}])
    add_text(s, 850, 302, 350, 252, [
        {"text": "Seuls 192 des 11,9 M de paramètres entraînables sont dans la tour de vision (3,15 M), et ils "
                 "déplacent pourtant le rappel feu seul de 13,9 pp — la classe où le langage seul plafonne.",
         "size": 14, "color": TEXT, "line": 1.32, "after": 10},
        {"text": "Stable entre graines : les trois graines vision+langage donnent 0,933, 0,933 et 0,914, toutes "
                 "au-dessus du langage seul (0,892) et de sa répétition (0,898).",
         "size": 14, "color": TEXT, "line": 1.32, "after": 10},
        {"text": "Sous-ensemble sans fuite : +2,85 pp [1,77, 3,97], p = 6,3e-7 — le gain n'est pas un artefact de "
                 "quasi-doublons.", "size": 14, "color": TEXT, "line": 1.32},
    ], name="c2 why card")
    conclusion_bar(s, 592, "L'adaptation langage seule apprend le format du rapport ; adapter la tour de vision "
                           "apprend au modèle à voir le feu, pas seulement à le décrire.")


def slide_14_c3(prs):
    s = content_slide(prs, "03  ·  CONTRIBUTION C3", "C3 — Face-à-face avec un YOLO26n ajusté", 14)
    rows = [
        ["Métrique", "VLM vision+langage", "YOLO seuil 0,25", "YOLO seuil 0,15", "Lecture"],
        ["Précision de scène (IC 95 %)", "0,933 [0,924, 0,941]", "0,924 [0,914, 0,932]", "0,927 [0,917, 0,936]",
         "contre 0,15 : +0,67 pp, n.s. (p = 0,21) ; sans fuite +1,59 pp (p = 0,018)"],
        ["Macro-F1", "0,882", "0,864", "0,867", "VLM +1,5 pp ; l'intervalle inclut 0 sur l'ensemble"],
        ["Rappel feu seul", "0,632", "0,722", "0,667", "Détecteur +9,0 pp à 0,25 ; +3,5 pp à 0,15, n.s."],
        ["Boîtes P/R @IoU 0,5 feu / fumée", "0,62/0,51 · 0,79/0,71", "0,66/0,65 · 0,75/0,75", "0,54/0,72 · 0,65/0,79",
         "À 0,15 : la précision feu passe sous le VLM, le rappel monte (F1 0,62 vs 0,56)"],
        ["Latence médiane / image", "5,87 s (sonde)", "0,018 s", "0,018 s", "Détecteur ≈ 330× plus rapide"],
        ["Sortie texte structurée", "Oui — JSON", "Non", "Non", "La capacité distinctive du VLM"],
        ["mAP50 / mAP50-95 YOLO", "sans scores", "0,723 / 0,394", "idem", "Métrique de détection, non comparable"],
    ]
    add_table(s, 60, 146, [190, 180, 170, 170, 450], rows, row_h=44, header_h=42, font=14, header_font=14,
              row_heights=[48, 40, 40, 48, 40, 40, 44],
              aligns=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.LEFT], name="c3 table")
    add_text(s, 60, 498, 1160, 40, [{"text": "YOLO26n : 60 époques (imgsz 640, lot 16, 4,3 h) sur la même partition sensible "
                                              "aux événements. Ligne 0,15 : seuil choisi sur la validation, test évalué une fois ; "
                                              "ligne 0,25 : seuil d'origine. Latence VLM : sonde de 40 images en mode image unique.",
                                       "size": 12.5, "color": FAINT, "line": 1.2}])
    conclusion_bar(s, 592, "Après réglage du seuil, le détecteur est à parité de précision (0,927 vs 0,933, n.s.) ; il reste "
                           "≈330× plus rapide et seul il donne un mAP — mais seul le VLM renvoie un rapport structuré en une passe.")


def slide_15_c4(prs):
    s = content_slide(prs, "03  ·  CONTRIBUTION C4", "C4 — Les fuites entre partitions sont réelles, mais modestes", 15)
    s.shapes.add_picture(str(ASSETS / "fig_leakage.png"), px(60), px(156), width=px(620), height=px(238))
    add_text(s, 60, 402, 620, 36, [{"text": "Modèle fuyant (partition dossiers) vs propre (sensible aux événements), sur "
                                            "le sous-ensemble vu lors de l'entraînement fuyant et sur celui non vu.",
                                     "size": 12.5, "color": FAINT, "line": 1.2}])
    add_card(s, 60, 446, 620, 118, fill=LIGHT2, line=LINE)
    add_text(s, 78, 456, 584, 100, [
        {"text": "Structure dossiers : 537 des 673 événements chevauchent les partitions ; listes : 0. Entraîner sur les "
                 "dossiers ajoute ~1,3 pp, concentrés sur les images déjà vues par le modèle fuyant (p = 6,1e-4) ; sur "
                 "les images non vues, l'écart n'est pas significatif (p = 0,52).", "size": 14, "color": TEXT,
         "line": 1.3},
    ], name="c4 card")
    rows = [
        ["Sous-ensemble", "n", "Propre", "Fuyant", "Propre − fuyant [IC 95 %]"],
        ["Vu par le modèle fuyant", "2 402", "0,882", "0,896", "−0,0137 [−0,0216, −0,0062]"],
        ["Non vu par les deux", "728", "0,923", "0,929", "−0,0055 [−0,0179, +0,0082]"],
        ["Jeu de test complet", "3 130", "0,892", "0,904", "fuyant +1,3 pp au total"],
    ]
    add_table(s, 720, 150, [140, 60, 75, 75, 210], rows, row_h=46, header_h=44, font=14, header_font=13.5,
              aligns=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER],
              name="c4 table")
    add_text(s, 720, 348, 500, 110, [
        {"text": "Les modèles propre et fuyant ne diffèrent que par leur partition d'entraînement : même modèle de base, "
                 "même rang LoRA, même planning, mêmes 3 130 enregistrements de test. Le modèle fuyant a été entraîné "
                 "sur 13 712 exemples (1 714 pas), le modèle propre sur 14 696 (1 837 pas).",
         "size": 14, "color": TEXT, "line": 1.32},
    ], name="c4 note")
    conclusion_bar(s, 592, "La partition sensible aux événements était le bon choix par défaut : la fuite gonfle "
                           "d'environ 1,3 pp, pas le résultat principal.")


def slide_16_c5(prs):
    s = content_slide(prs, "03  ·  CONTRIBUTION C5", "C5 — Un plancher de bruit honnête : graines et décodage glouton", 16)
    rows = [
        ["Graine", "Précision", "Macro-F1", "Rappel feu seul", "Préc. sans fuite"],
        ["3407", "0,933", "0,882", "0,632", "0,925"],
        ["1234", "0,933", "0,885", "0,618", "0,921"],
        ["2025", "0,914", "0,857", "0,535", "0,904"],
        ["Moy. ± σ", "0,927 ± 0,011", "0,875 ± 0,015", "—", "0,917 ± 0,011"],
    ]
    add_table(s, 60, 148, [120, 130, 120, 130, 120], rows, row_h=40, header_h=42, font=15, header_font=14,
              highlight_rows=(4,), bold_rows=(4,), name="seeds table")
    add_text(s, 60, 356, 560, 20, [{"text": "Modèle vision+langage, trois graines d'entraînement, n = 3 130.",
                                       "size": 12.5, "color": FAINT, "line": 1.0}])
    add_text(s, 60, 388, 560, 180, [
        {"text": "La graine 2025 est 1,92 pp sous la graine 3407 (apparié −0,0192 [−0,0272, −0,0109], p = 3,7e-6) ; la "
                 "graine 1234 est indiscernable de 3407 (−0,06 pp, p = 0,93).",
         "size": 14.5, "color": TEXT, "line": 1.34, "after": 10},
        {"text": "La répétition langage seul a bougé de +0,64 pp (p = 0,045). La dispersion entre graines est réelle et "
                 "doit figurer à côté du résultat : le résumé honnête est 0,927 ± 0,011, pas un 0,933 isolé.",
         "size": 14.5, "color": TEXT, "line": 1.34},
    ], name="c5 left text")

    rows2 = [
        ["Accord avec l'évaluation sauvegardée (300 images)", "Répétition image unique", "Relance par lots"],
        ["Même étiquette de scène et drapeaux", "94,3 %", "96,0 %"],
        ["Texte de sortie identique", "37,3 %", "81,3 %"],
        ["Même nombre d'objets", "95,7 %", "98,3 %"],
        ["IoU médian des boîtes vs sauvegarde", "0,950", "1,000"],
    ]
    add_table(s, 660, 148, [290, 135, 135], rows2, row_h=40, header_h=42, font=14.5, header_font=13.5,
              name="decoding table")
    add_text(s, 660, 368, 560, 20, [{"text": "Décodage glouton, modèle langage seul, 300 images stratifiées (75 par "
                                              "classe).", "size": 12.5, "color": FAINT, "line": 1.0}])
    add_text(s, 660, 400, 560, 160, [
        {"text": "Le décodage glouton inverse environ 4–6 % des étiquettes de scène en mode par lots ou lors d'une "
                 "relance, et seulement 37 % des textes sont identiques quand la même image est régénérée une à une.",
         "size": 14.5, "color": TEXT, "line": 1.34, "after": 10},
        {"text": "La dispersion entre graines (σ 1,1 pp) et le gain de la tour de vision (+4,15 pp) exigent des tests "
                 "appariés et des graines répétées : un écart d'une seule exécution sous ~4 pp ne doit pas être "
                 "surinterprété.", "size": 14.5, "color": TEXT, "line": 1.34},
    ], name="c5 right text")
    conclusion_bar(s, 592, "Rapporter des intervalles sur les images de test et la dispersion sur les entraînements : "
                           "avec trois graines, le résultat s'écrit 0,927 ± 0,011.")


def slide_17_c6(prs):
    s = content_slide(prs, "03  ·  CONTRIBUTION C6", "C6 — Limites pratiques : résolution, feu seul, latence", 17)
    cards = [
        ("Images 512 pixels", "−2,4 pp", "précision de scène", [
            "Macro-F1 0,824 → 0,772 ; rappel feu seul 0,493 → 0,375 ; boîtes 0,46/0,37 → 0,46/0,34.",
            "Entraînement 77 vs 107 min (−28 %), pic 4,67 vs 4,80 Go : peu de mémoire gagnée, précision perdue."]),
        ("Scènes de feu seul", "0,632", "rappel, classe la plus faible", [
            "Fumée seule 0,911, les deux 0,904, aucun 0,989 ; 144 images, 53 manquées.",
            "Le détecteur bat le VLM sur cette classe : rappel 0,722 contre 0,632."]),
        ("Latence et localisation", "5,87 s", "médiane par image", [
            "95e centile 18,7 s ; 10,3 jetons/s ; pic mémoire de génération 2,82 Go.",
            "Boîtes P/R 0,62/0,51 feu, 0,79/0,71 fumée ; pas de scores de confiance, donc pas de mAP."]),
    ]
    for i, (title, value, vlabel, lines) in enumerate(cards):
        x = 60 + i * 392
        add_card(s, x, 146, 376, 226, fill=WHITE, line=LINE)
        add_text(s, x + 18, 158, 340, 26, [{"text": title, "size": 17, "bold": True, "color": PRIMARY, "line": 1.0}])
        add_text(s, x + 18, 190, 340, 46, [{"text": value, "size": 36, "bold": True, "color": TEXT, "line": 1.0}])
        add_text(s, x + 18, 236, 340, 20, [{"text": vlabel, "size": 13, "bold": True, "color": MUTED, "line": 1.0}])
        paras = [{"text": t, "size": 12.5, "color": TEXT, "line": 1.28, "after": 6} for t in lines]
        add_text(s, x + 18, 260, 340, 104, paras, name=f"c6 card {i}")

    add_card(s, 60, 388, 1160, 170, fill=LIGHT2, line=LINE)
    add_text(s, 78, 400, 540, 26, [{"text": "Ce que ces limites impliquent", "size": 17, "bold": True,
                                      "color": PRIMARY, "line": 1.0}])
    add_text(s, 78, 432, 540, 112, [
        {"text": "À environ 6 s par image, le modèle est un outil de triage ou d'audit, pas un détecteur temps réel : "
                 "1 000 images prennent ~1,6 h sur un GPU portable. À associer à un détecteur pour les boîtes ; sa "
                 "valeur est la description structurée que le détecteur ne produit pas.", "size": 14, "color": TEXT,
         "line": 1.32},
    ], name="c6 meaning")
    add_text(s, 660, 400, 540, 26, [{"text": "Pas encore mesuré", "size": 17, "bold": True, "color": PRIMARY,
                                      "line": 1.0}])
    add_text(s, 660, 432, 540, 112, [
        {"text": "Images de caméras hors D-Fire ; faux positifs difficiles (brouillard, vapeur, poussière, coucher de "
                 "soleil) ; comparaison avec un détecteur à seuil réglé ; évaluation du modèle final en mode image "
                 "unique ; calibration des sorties sans score de confiance.", "size": 14, "color": TEXT, "line": 1.32},
    ], name="c6 not measured")
    conclusion_bar(s, 592, "Utile là où un rapport structuré et vérifiable compte plus que les millisecondes ; ne "
                           "remplace pas un détecteur.")


def slide_18_section(prs):
    section_slide(prs, "04", "Limites, robustesse et étapes suivantes", [
        "Ce qu'un relecteur attaque : confusion format/perception, variance des graines, écart de protocole, anomalie de temps, détecteur non réglé, pas de jeu externe",
        "Ce que le programme de corrections a déjà fermé — et ce qu'il a changé",
        "Ce qui reste avant que l'affirmation soit prête pour le terrain",
    ], 18)


def slide_19_v2(prs):
    s = content_slide(prs, "04  ·  ROBUSTESSE", "Le programme de corrections : état et effet de chaque correction", 19)
    rows = [
        ["Attaque", "État", "Résultat / effet"],
        ["A  Format vs perception", {"text": "Fait", "color": PRIMARY, "bold": True},
         "Base 0,813 de précision parmi les sorties valides vs 0,945 vision+langage ; apparié valides +0,152 [0,134, 0,171], p = 1,2e-61"],
        ["B  Variance des graines", {"text": "Fait — 3 graines", "color": PRIMARY, "bold": True},
         "0,933 / 0,933 / 0,914 → moyenne 0,927 ± 0,011 ; graine 2025 −1,92 pp (p = 3,7e-6) ; le résultat devient 0,927 ± 0,011"],
        ["C  Protocole image unique", {"text": "Fait — 3 130 images", "color": PRIMARY, "bold": True},
         "Précision en image unique 0,933 [0,924, 0,941] ; apparié contre lots −0,1 pp [−0,3, +0,2], p = 0,80 — le protocole n'est pas un facteur"],
        ["D  Anomalie de temps d'entraînement", {"text": "Fait — re-chronométrage", "color": PRIMARY, "bold": True},
         "Re-chronométrage du langage seul : 87,4 min contre 106,9 / 109,7 ; graines vision 164,5 / 162,8 contre 19,6 min (mêmes 1 837 pas, 1,30e17 FLOPs) — 19,6 min est une valeur aberrante"],
        ["E  Seuil du détecteur", {"text": "Fait — réglé sur validation", "color": PRIMARY, "bold": True},
         "Seuil 0,15 choisi sur la validation ; précision test 0,927 [0,917, 0,936], macro-F1 0,867 ; contre le VLM +0,67 pp [−0,38, +1,63], p = 0,21 — parité de précision"],
        ["F  Jeu externe + audit", {"text": "Partiel", "color": AMBER, "bold": True},
         "Feuille d'audit de 100 images exportée (60 aléatoires + 40 erreurs du modèle) ; verdicts humains et jeu externe / faux positifs difficiles encore ouverts"],
    ]
    add_table(s, 60, 148, [230, 170, 760], rows, row_h=52, header_h=40, font=14, header_font=14,
              row_heights=[50, 50, 50, 56, 56, 50], aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.LEFT],
              first_col_bold=True, name="v2 table")
    conclusion_bar(s, 592, "Trois corrections ont changé le résultat (A l'a reformulé ; B a élargi l'intervalle à "
                           "0,927 ± 0,011 ; E a fait du détecteur un pair en précision), C a clos une objection de "
                           "protocole, D a dissous une anomalie, F reste ouverte.")


def slide_20_conclusions(prs):
    s = content_slide(prs, "04  ·  CONCLUSIONS", "Ce que le projet établit", 20)
    blocks = [
        ("01", "Une recette reproductible",
         "Qwen3-VL-2B en 4 bits + LoRA r = 8 (11,9 M de paramètres) sur un seul GPU portable de 8 Go : 1 époque, "
         "87–165 min, 0,933 de précision de scène et 98,7 % de schémas valides sur 3 130 images."),
        ("02", "La tour de vision compte",
         "+4,15 pp de précision, +5,77 pp de macro-F1 et +13,9 pp de rappel feu seul par rapport à l'adaptation "
         "langage seule ; p apparié = 8,8e-18 ; cohérent entre graines à 0,927 ± 0,011."),
        ("03", "Le détecteur reste la référence de vitesse",
         "YOLO26n est ≈ 330× plus rapide et meilleur sur les boîtes feu (F1 0,62 vs 0,56) ; seuil réglé sur la "
         "validation, il égale la précision de scène (0,927 vs 0,933, n.s.) — seul le VLM renvoie un texte structuré."),
        ("04", "L'évaluation est honnête sur son plancher",
         "537 des 673 événements fuient avec les dossiers (≈ 1,3 pp de gonflement) ; le décodage glouton inverse "
         "4–6 % des étiquettes ; la dispersion entre graines est de 1,1 pp ; le rappel feu seul (0,632) reste la "
         "faiblesse ouverte."),
    ]
    for i, (num, title, text) in enumerate(blocks):
        x = 60 + (i % 2) * 588
        y = 148 + (i // 2) * 196
        add_card(s, x, y, 572, 180, fill=WHITE, line=LINE)
        add_text(s, x + 20, y + 16, 54, 40, [{"text": num, "size": 30, "bold": True, "color": PRIMARY, "line": 1.0}])
        add_text(s, x + 82, y + 18, 470, 30, [{"text": title, "size": 19, "bold": True, "color": TEXT, "line": 1.1}])
        add_text(s, x + 20, y + 62, 530, 104, [{"text": text, "size": 14.5, "color": TEXT, "line": 1.34}],
                 name=f"conclusion block {i}")
    conclusion_bar(s, 592, "Un modèle vision-langage 2B avec un adaptateur de 11,9 M de paramètres est un rapporteur "
                           "structuré feu/fumée crédible sur D-Fire ; l'usage terrain exige des images externes, des faux "
                           "positifs difficiles et un détecteur pour les boîtes.")


def slide_21_thanks(prs):
    s = new_slide(prs, bg=DEEP)
    add_text(s, 60, 200, 900, 80, [{"text": "Merci", "size": 60, "bold": True, "color": WHITE, "line": 1.0}])
    add_rect(s, 60, 300, 80, 3, fill=MID)
    add_text(s, 60, 326, 1000, 34, [{"text": "Questions et discussion", "size": 22, "color": PALE, "line": 1.1}])
    add_text(s, 60, 420, 1120, 80, [
        {"text": "0,933 de précision de scène  ·  98,7 % de schémas valides  ·  11,9 M de paramètres entraînables  ·  "
                 "3 graines à 0,927 ± 0,011  ·  YOLO réglé 0,927",
         "size": 19, "bold": True, "color": WHITE, "line": 1.3},
    ], name="thanks key line")
    add_text(s, 60, 660, 1000, 24, [{"text": "Projet de recherche ForFire  ·  D-Fire + Qwen3-VL-2B-Instruct  ·  Décembre 2026",
                                       "size": 13, "color": RGBColor(0x9F, 0xB6, 0xDC), "line": 1.0}])


def main() -> int:
    ASSETS.mkdir(parents=True, exist_ok=True)
    for name in ("fig_architecture.png", "fig_scene_results.png", "fig_leakage.png"):
        src = ROOT / "paper" / "figures" / name
        if src.is_file() and not (ASSETS / name).is_file():
            shutil.copyfile(src, ASSETS / name)

    WARNINGS.clear()
    prs = Presentation()
    prs.slide_width = px(1280)
    prs.slide_height = px(720)

    builders = [
        slide_01_cover, slide_02_contents, slide_03_section, slide_04_task, slide_05_audit,
        slide_06_section, slide_07_method, slide_08_main, slide_09_errors, slide_10_section,
        slide_11_overview, slide_12_c1, slide_13_c2, slide_14_c3, slide_15_c4, slide_16_c5,
        slide_17_c6, slide_18_section, slide_19_v2, slide_20_conclusions, slide_21_thanks,
    ]
    for fn in builders:
        fn(prs)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT))
    print(f"wrote {OUT} ({len(prs.slides)} slides)")
    if WARNINGS:
        print(f"{len(WARNINGS)} layout warnings:")
        for w in WARNINGS:
            print("  -", w)
    else:
        print("no layout warnings")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
