Smart Checkout AI 🛒

Une caisse intelligente qui reconnaît des produits sur une image ou une vidéo, les compte et génère le ticket en dirhams. Projet réalisé pour le hackathon GenHacks.

Démo en ligne : https://VOTRE-APP.streamlit.app
Vidéo : https://youtu.be/VOTRE_VIDEO

Fonctionnalités
Détection de produits sur une image, avec encadrement
Analyse vidéo avec suivi des objets pour limiter les doublons
Panier et total en MAD
Export du ticket et du catalogue en CSV
Technologies

Python, PyTorch, torchvision (Faster R-CNN ResNet-50 FPN), OpenCV, pandas et Streamlit.

Installation

Python 3.12 est recommandé.

bash
git clone https://github.com/VOTRE_NOM/Smart-Checkout-AI.git
cd Smart-Checkout-AI
python -m venv .venv
source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt
streamlit run platform/streamlit_app.py

Les poids du modèle sont téléchargés à la première analyse.

Structure
platform/            Interface Streamlit
src/object_counter/  Détection, modèle et données
scripts/train.py     Entraînement
configs/             Configuration et prix (prices.csv)
Entraînement (optionnel)

Placez les images et les annotations COCO aux chemins indiqués dans configs/baseline.yaml, puis :

bash
pip install -r requirements-train.txt
python scripts/train.py --limit-images 20

Retirez --limit-images pour utiliser toutes les images.

Limites
Sans checkpoint entraîné, seules les catégories génériques COCO sont reconnues.
Les prix sont des exemples de démonstration.
L'analyse vidéo est limitée aux premières images (MAX_FRAMES) et lente sans GPU.
Le suivi simple peut recompter un objet masqué ou déplacé rapidement.
Prochaines étapes
Entraîner le modèle sur des produits alimentaires marocains
Ajouter la détection en direct par caméra
Améliorer le suivi des objets
=======
# Smart-Checkout-AI