import numpy as np
import matplotlib.pyplot as plt
import pickle


def unpickle(file):
    """Charge un fichier pickle de CIFAR-10"""
    with open(file, "rb") as fo:
        dict = pickle.load(fo, encoding="bytes")
    return dict


# 1. CHARGEMENT DES DONNÉES CIFAR-10
def charger_cifar10(fichier_path):
    """
    Charge un batch de données CIFAR-10

    Paramètres:
        fichier_path: chemin vers le fichier (ex: 'data_batch_1')

    Retourne:
        images: array de forme (n_images, 32, 32, 3) en RGB
        labels: array des étiquettes de classe
    """
    data = unpickle(fichier_path)

    # Les données sont stockées sous forme de vecteurs de 3072 éléments
    # (1024 rouge + 1024 vert + 1024 bleu)
    images = data[b"data"]
    labels = data[b"labels"]

    # Reshape en (n_images, 3, 32, 32) puis transpose en (n_images, 32, 32, 3)
    images = images.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)

    return images, np.array(labels)


# 2. CONVERSION RGB -> NIVEAUX DE GRIS
def rgb_vers_gris(images_rgb):
    """
    Convertit des images RGB en niveaux de gris

    Formule: I_gris = (R + G + B) / 3

    Paramètres:
        images_rgb: array de forme (n_images, H, W, 3)

    Retourne:
        images_gris: array de forme (n_images, H, W)
    """
    # Moyenne sur le dernier axe (les 3 canaux RGB)
    images_gris = np.mean(images_rgb, axis=-1)
    return images_gris


# 3. VECTORISATION DES IMAGES
def vectoriser_images(images_gris):
    """
    Transforme des images matricielles en vecteurs

    Paramètres:
        images_gris: array de forme (n_images, H, W)

    Retourne:
        X: matrice de forme (n_images, H*W) = (n_images, 1024)
    """
    n_images = images_gris.shape[0]
    # Aplatit chaque image en un vecteur ligne
    X = images_gris.reshape(n_images, -1)
    return X


# 4. CALCUL DE LA DISTANCE EUCLIDIENNE
def distance_euclidienne(x1, x2):
    """
    Calcule la distance euclidienne entre deux vecteurs

    Formule: d(x1, x2) = ||x1 - x2||_2 = sqrt(sum((x1_i - x2_i)^2))

    Paramètres:
        x1, x2: vecteurs de même dimension

    Retourne:
        distance: scalaire
    """
    return np.linalg.norm(x1 - x2)


# 5. RECHERCHE D'IMAGES SIMILAIRES
def trouver_image_similaire(X, image_requete_idx, k=1):
    """
    Trouve les k images les plus similaires à une image requête

    Paramètres:
        X: matrice de données (n_images, n_pixels)
        image_requete_idx: index de l'image requête
        k: nombre d'images similaires à retourner

    Retourne:
        indices: indices des k images les plus similaires (exclut l'image elle-même)
        distances: distances correspondantes
    """
    q = X[image_requete_idx]  # Vecteur de l'image requête

    # Calcule toutes les distances
    distances = np.array([distance_euclidienne(q, X[i]) for i in range(len(X))])

    # Trie les indices par distance croissante
    indices_tries = np.argsort(distances)

    # Exclut l'image elle-même (distance 0) et prend les k suivants
    indices_similaires = indices_tries[1 : k + 1]
    distances_similaires = distances[indices_similaires]

    return indices_similaires, distances_similaires


# 6. VISUALISATION DES RÉSULTATS
def afficher_comparaison(
    images_originales, image_requete_idx, indices_similaires, distances, labels
):
    """
    Affiche l'image requête et les images similaires trouvées

    Paramètres:
        images_originales: images RGB originales
        image_requete_idx: index de l'image requête
        indices_similaires: indices des images similaires
        distances: distances correspondantes
        labels: étiquettes des classes
    """
    n_similaires = len(indices_similaires)

    # Noms des classes CIFAR-10
    noms_classes = [
        "airplane",
        "automobile",
        "bird",
        "cat",
        "deer",
        "dog",
        "frog",
        "horse",
        "ship",
        "truck",
    ]

    fig, axes = plt.subplots(1, n_similaires + 1, figsize=(15, 3))

    # Affiche l'image requête
    axes[0].imshow(images_originales[image_requete_idx])
    axes[0].set_title(f"Requête\nClasse: {noms_classes[labels[image_requete_idx]]}")
    axes[0].axis("off")

    # Affiche les images similaires
    for i, (idx, dist) in enumerate(zip(indices_similaires, distances)):
        axes[i + 1].imshow(images_originales[idx])
        axes[i + 1].set_title(
            f"Similar {i+1}\nDist: {dist:.2f}\nClasse: {noms_classes[labels[idx]]}"
        )
        axes[i + 1].axis("off")

    plt.tight_layout()
    plt.show()


# 7. ANALYSE DES RÉSULTATS
def analyser_resultats(labels, image_requete_idx, indices_similaires):
    """
    Analyse si les images trouvées sont de la même classe que la requête

    Paramètres:
        labels: étiquettes des classes
        image_requete_idx: index de l'image requête
        indices_similaires: indices des images similaires
    """
    classe_requete = labels[image_requete_idx]
    classes_similaires = labels[indices_similaires]

    print(f"\nAnalyse des résultats:")
    print(f"Classe de la requête: {classe_requete}")
    print(f"Classes trouvées: {classes_similaires}")

    n_correct = np.sum(classes_similaires == classe_requete)
    taux_reussite = n_correct / len(indices_similaires) * 100

    print(
        f"Taux de réussite: {n_correct}/{len(indices_similaires)} ({taux_reussite:.1f}%)"
    )

    return taux_reussite


# 8. SCRIPT PRINCIPAL
def main():
    """Fonction principale qui exécute tout le pipeline"""

    print("=" * 50)
    print("TD - Algèbre linéaire et données images")
    print("=" * 50)

    # Charge les données (tu dois spécifier le chemin vers ton fichier)
    print("\n1. Chargement des données CIFAR-10...")
    images_rgb, labels = charger_cifar10("cifar-10-batches-py/data_batch_1")
    print(f"   Nombre d'images chargées: {len(images_rgb)}")
    print(f"   Forme d'une image RGB: {images_rgb[0].shape}")

    n_images = 1000
    images_rgb = images_rgb[:n_images]
    labels = labels[:n_images]

    # Conversion en niveaux de gris
    print("\n2. Conversion RGB -> Niveaux de gris...")
    images_gris = rgb_vers_gris(images_rgb)
    print(f"   Forme d'une image en gris: {images_gris[0].shape}")

    # Vectorisation
    print("\n3. Vectorisation des images...")
    X = vectoriser_images(images_gris)
    print(f"   Forme de la matrice X: {X.shape}")
    print(f"   Interprétation: {X.shape[0]} images × {X.shape[1]} pixels")

    # Recherche d'images similaires
    print("\n4. Recherche d'images similaires...")
    image_requete_idx = 42
    k = 5

    indices_similaires, distances = trouver_image_similaire(X, image_requete_idx, k)

    print(f"   Image requête: index {image_requete_idx}")
    print(f"   Images similaires trouvées (indices): {indices_similaires}")
    print(f"   Distances: {distances}")

    # Visualisation
    print("\n5. Visualisation des résultats...")
    afficher_comparaison(
        images_rgb, image_requete_idx, indices_similaires, distances, labels
    )

    # Analyse
    print("\n6. Analyse des résultats...")
    taux_reussite = analyser_resultats(labels, image_requete_idx, indices_similaires)

    # Discussion
    print("\n" + "=" * 50)
    print("INTERPRÉTATION ET LIMITES")
    print("=" * 50)
    print(
        """
Observations:
- La distance euclidienne compare pixel par pixel
- Elle est sensible aux décalages spatiaux
- Deux images de même classe peuvent être éloignées si elles sont décalées
- Deux images de classes différentes peuvent être proches si elles ont des couleurs similaires

Limites:
- Pas de notion de structure ou de forme
- Sensible au bruit et aux variations d'illumination
- Ne capture pas les concepts sémantiques

Améliorations possibles (non implémentées ici):
- Normalisation des vecteurs (norme L2)
- Autres distances (cosinus, Manhattan)
- Réduction de dimension (PCA, ACP)
- Descripteurs plus sophistiqués (histogrammes, features)
    """
    )


if __name__ == "__main__":
    main()
