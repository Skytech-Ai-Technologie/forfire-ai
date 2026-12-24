# Travaux futurs pour valider ForFire

Ce document décrit ce qui reste à faire pour transformer le prototype en une publication complète et un outil opérationnel. Chaque section indique les données nécessaires, la commande à lancer, et la contribution qu'elle apporte.

## 1. Évaluation sur des hard negatives

### Objectif
Mesurer le taux d'alarmes fausses sur des images sans feu ni fumée : brouillard, buée, vapeur de cheminée, poussières, couchers de soleil, reflets d'eau, etc.

### Données à fournir

1. Un répertoire `data/external/images/` avec les images.
2. Un fichier `data/external/labels.csv` avec deux colonnes :

| image | scene_label |
|-------|-------------|
| image01.jpg | neither (brouillard) |
| image02.jpg | smoke_only (buée sur fenêtre) |
| image03.jpg | neither (coucher de soleil) |

Les valeurs possibles pour `scene_label` sont : `fire_only`, `smoke_only`, `fire_and_smoke`, `neither`.

### Commande

```cmd
v2_61_FIX_F_eval_external_set.cmd
```

### Contribution

- Taux de faux-positifs réel (pas seulement sur D-Fire).
- Preuve que le modèle ne s'arrête pas à n'importe quelle image "brumeuse".

---

## 2. Audit manuel des erreurs (fix F)

### Objectif
Identifier, avec un annotateur humain, si le modèle fait de vraies erreurs ou si l'annotation de référence est elle-même imparfaite.

### Données à fournir

Ouvrir `outputs/audit/audit_template.csv` et remplir les colonnes :

- `audit_verdict` : `correct` / `model_error` / `annotation_error` / `ambiguous`
- `audit_notes` : commentaire court

### Commande

```cmd
v2_60_FIX_F_audit_sheet.cmd
```

### Contribution

- Évaluation qualitative des erreurs du modèle (hallucination vs mauvaise interprétation).
- Détecter les erreurs récurrentes (feu seul mal classé, etc.).

---

## 3. Évaluation sur un autre dataset

### Objectif
Valider que le modèle ne mémorise pas D-Fire en particulier, mais apprend bien le concept général de feu/fumée.

### Datasets possibles

| Dataset | Taille | Sources | Type |
|---------|--------|---------|------|
| FIgLib / FIgLib-3k | ~25 000 images | caméras fixes Californie | smoke only |
| FSDD (Kaggle) | ~10 000 images | web / caméras | fire + smoke |
| FireLoc / FireSAR | ~5 000 images | satellites / caméras | fire only |
| Crown Fire | ~3 000 images | aériennes + terrestres | fire + smoke |
| WildFireNet | ~5 000 images | drones | fire + smoke |
| Tropos | varié | caméras thermiques + RGB | fire + smoke |

### Méthode

1. Télécharger et convertir le dataset dans le format `data/external/` (images + labels.csv).
2. Lancer la commande d'évaluation `v2_61_FIX_F_eval_external_set.cmd`.
3. Comparer les résultats à ceux de D-Fire : accuracy, recall, taux de faux-positifs.

### Contribution

- Preuve de généralisation hors de D-Fire.
- Si le modèle conserve de bonnes performances, c'est une preuve forte de sa robustesse.

---

## 4. Validation sur plusieurs types de caméras

### Objectif
Mesurer si le modèle dépend du type de caméra (fixe, mobile, thermique, drone, satellite).

### Données à fournir

1. Images de chaque type de caméra.
2. Labels avec la colonne `camera_type` (ajoutée au CSV) : `fixed`, `mobile`, `thermal`, `drone`, `satellite`.

### Contribution

- Analyse par type de caméra (accuracy, recall, faux-positifs).
- Déterminer si le modèle est robuste aux différents types d'images.

---

## 5. Validation multi-régions géographiques

### Objectif
Mesurer si le modèle généralise d'une région à l'autre (Europe, Amérique du Nord, Asie, Australie).

### Données à fournir

1. Images de chaque région.
2. Labels avec la colonne `region` (ajoutée au CSV) : `europe`, `north_america`, `asia`, `australia`, etc.

### Contribution

- Analyse par région.
- Déterminer si le modèle est sensible au climat ou au paysage.

---

## 6. Évaluation sur vidéo continue (not images isolées)

### Objectif
Tester le modèle sur des flux vidéo, pas des images isolées.

### Données à fournir

1. Fichiers vidéo (MP4).
2. Extraire des images à une fréquence (ex : 1 image/second).
3. Labels par image ou par frame.

### Contribution

- Mesure de la latence par image vs latence par flux.
- Détection de mouvement et de croissance du feu.
- Stabilité des prédictions sur les frames consécutives.

---

## 7. Analyse de détection de croissance du feu

### Objectif
Mesurer si le modèle peut détecter l'évolution du feu (taille, intensité) sur une séquence de frames.

### Méthode

1. Extraire une séquence de frames (ex : 10-30 secondes d'une vidéo).
2. Passer chaque frame au modèle.
3. Analyser les changements de scores (fire_detected, nombre de box, taille des box).

### Contribution

- Preuve que le modèle peut être utilisé pour le suivi de feu en continu.
- Mesure de la détection de croissance du feu.

---

## 8. Validation sur images satellites

### Objectif
Tester le modèle sur des images satellites (GOES, Meteosat, Sentinel) pour la détection de feux de forêt.

### Datasets possibles

| Dataset | Source | Fréquence | Résolution |
|---------|--------|-----------|------------|
| GOES Fire | NASA GOES-16/17 | 5-10 min | 2 km |
| Meteosat Fire | EUMETSAT | 15 min | 3 km |
| Sentinel-2 | Copernicus | 5 jours | 10 m |
| MODIS Fire | NASA MODIS | 1-2 jours | 500 m |

### Contribution

- Mesure de la détection de feu à l'échelle du globe.
- Détection précoce (avant que le feu soit visible en caméras fixes).

---

## 9. Validation sur images aériennes / drone

### Objectif
Tester le modèle sur des images aériennes (drones, hélicoptères, avions).

### Datasets possibles

| Dataset | Source | Type |
|---------|--------|------|
| UAV fire | Kaggle / GitHub | images drones |
| FireLoc aerial | recherche académique | aerial + ground |
| FireSAR | SAR | images satellite |

### Contribution

- Mesure de la détection de feu à haute résolution.
- Détection de foyers petits mais intenses (visibles en drone mais pas en satellite).

---

## 10. Évaluation de latence et détection en temps réel

### Objectif
Mesurer la latence en conditions réelles : détection en continu, latence entre l'arrivée de l'image et l'alarme.

### Commande

```cmd
v2_61_FIX_F_eval_external_set.cmd  (avec la colonne latency)
```

### Contribution

- Mesure de latence par image.
- Mesure de latence par flux.
- Estimation du nombre d'images traitées par seconde.

---

## 11. Validation avec annotateurs humains (inter-annotateur)

### Objectif
Mesurer la concordance entre plusieurs annotateurs humains pour valider que le modèle est aussi bon qu'un annotateur humain.

### Méthode

1. Envoyer un ensemble d'images à 2-3 annotateurs.
2. Mesurer le kappa de Cohen (ou Krippendorff's alpha) entre annotateurs.
3. Mesurer la performance du modèle par rapport à l'inter-annotateur.

### Contribution

- Preuve que le modèle est fiable.
- Mesure de la difficulté de la tâche pour l'homme.

---

## 12. Validation sur images de feu de forêt (large scale)

### Objectif
Tester le modèle sur des images de feux de forêt à grande échelle (vue satellite + vue terrestre).

### Contribution

- Mesure de la détection de feu à grande échelle.
- Détection précoce de feu de forêt (avant qu'il ne soit visible au sol).

---

## Ordre recommandé des travaux

| Priorité | Travail | Effort estimé | Impact |
|----------|---------|---------------|--------|
| P1 | Hard negatives (1) | Faible | Élevé |
| P1 | Audit erreurs (2) | Faible | Élevé |
| P2 | Évaluation sur FIgLib (3) | Moyen | Élevé |
| P2 | Évaluation sur FSDD (3) | Moyen | Élevé |
| P3 | Vidéos (6) | Moyen | Moyen |
| P4 | Satellites (8) | Élevé | Élevé |
| P5 | Multi-régions (5) | Moyen | Moyen |
| P6 | Drones (9) | Élevé | Moyen |
| P7 | Inter-annotateur (11) | Faible | Moyen |
| P8 | Latence en temps réel (10) | Faible | Faible |

---

## Résumé

Ce projet a produit un prototype scientifique valide, mais il lui manque deux choses principales :

1. **Une validation sur des images "hard"** — ce sont des images où le modèle pourrait être trompé (brouillard, buée, etc.). C'est le test le plus important pour valider la robustesse du modèle.

2. **Une validation sur un autre dataset** — pour prouver que le modèle généralise et ne mémorise pas seulement D-Fire.

Le fichier `data/external/` est déjà en place, il suffit de rajouter les images et le fichier labels.csv, puis lancer la commande.
