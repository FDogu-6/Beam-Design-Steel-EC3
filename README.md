# Calculateur de Poutres Acier EC3

Application Python avec interface graphique permettant de dimensionner et vérifier des poutres en acier selon l'Eurocode 3 (EC3).

## Fonctionnalités

- Calcul des poutres par la méthode des éléments finis (FEM).
- Gestion des charges réparties et des moments sur les axes fort et faible.
- Calcul des efforts tranchants, moments fléchissants, torsion et déplacements.
- Vérification des critères de résistance et de service selon l'Eurocode 3.
- Classification automatique des sections acier.
- Vérification du flambement latéral (LTB) et des critères de déformation.
- Visualisation du modèle de poutre en 3D.
- Génération de diagrammes :
  - efforts tranchants,
  - moments fléchissants,
  - déformations,
  - torsion.
- Interface graphique interactive avec Tkinter.

## Dépendances

Installer les bibliothèques nécessaires :

```bash
pip install numpy matplotlib tkinter
```

Selon la configuration, d'autres dépendances peuvent être nécessaires.

## Lancement

```bash
python main.py
```

*(Remplacer `main.py` par le nom du fichier principal.)*

## Utilisation

1. Choisir la section acier.
2. Définir les portées de la poutre.
3. Saisir les charges et les conditions d'appui.
4. Lancer le calcul.
5. Consulter les diagrammes, les vérifications EC3 et les résultats numériques.
