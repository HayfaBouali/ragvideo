# 🎬 VideoRAG : recherche multimodale dans une vidéo

**[▶ Démo en ligne](https://ragvideo-wv3nxv6k2g3yfmtjlp8go5.streamlit.app)** · Code : ce dépôt

> **English summary.** VideoRAG is a multimodal retrieval app for a single video. Frames are extracted with OpenCV, embedded with **SigLIP 2** (OpenCLIP), and stored in **Chroma** (via LangChain). You can search the video by **text**, by **image** (verdict YES / CLOSE / NO), or by **voice** (Whisper transcribes and translates your spoken question to English). The UI is built with **Streamlit**. The online demo is a lightweight version (text and image search only); voice search runs locally.

## Présentation

VideoRAG permet de chercher un moment précis dans une vidéo, sans transcription ni étiquettes :

- **Par texte** : on décrit une scène en anglais (« a technician inspecting a machine ») et l'application affiche les frames correspondantes.
- **Par image** : on dépose une photo et l'application dit si elle se trouve dans la vidéo (**OUI / PROCHE / NON**) et à quel moment.
- **Par la voix** *(version locale)* : on pose sa question au micro dans sa langue (français, arabe, anglais…), Whisper la transcrit puis la traduit en anglais, et la recherche par texte fait le reste.

Pour chaque résultat, le bouton **▶ Lire** lance la vidéo au moment de la frame retrouvée.

Projet réalisé dans le cadre d'un atelier de l'ESSAT (Gabès).

## Aperçu

| Recherche par texte | Recherche par image | Recherche par la voix (local) |
|---|---|---|
| ![texte](docs/texte.png) | ![image](docs/image.png) | ![voix](docs/voix.png) |

## Comment ça marche

```
Vidéo ──► OpenCV (1 frame / s) ──► SigLIP 2 (vecteurs de 768 nombres) ──► Chroma
                                                                            ▲
Question (texte, image ou voix) ──► SigLIP 2 ──► voisins les plus proches ──┘
                                                          │
                                                          ▼
                                       frames + ▶ Lire au bon moment (Streamlit)
```

1. **Indexation (une fois par vidéo)** : une frame par seconde est extraite avec OpenCV, encodée par lots de 16 avec SigLIP 2, puis stockée dans Chroma avec son horodatage. Une indexation interrompue reprend là où elle s'était arrêtée.
2. **Recherche (à chaque question)** : SigLIP 2 place images et textes dans le **même espace vectoriel**. La question est encodée, puis Chroma renvoie les frames les plus proches par **similarité cosinus**.
3. **Verdict image** : cosinus ≥ 0,90 → OUI ; ≥ 0,75 → PROCHE ; sinon NON.
4. **Voix** : Whisper (`openai/whisper-small`) transcrit la parole et la traduit en anglais, car SigLIP 2 comprend mieux l'anglais.

## Technologies

| Rôle | Outil |
|---|---|
| Modèle multimodal | SigLIP 2 (`ViT-B-16-SigLIP2`) via OpenCLIP |
| Base vectorielle | Chroma, via LangChain |
| Lecture vidéo | OpenCV |
| Reconnaissance vocale | Whisper (transformers) + PyAV |
| Interface | Streamlit |
| Gestion du projet | uv, Python 3.13 |

## Structure du projet

```
ragvideo/
├── app.py              # Interface Streamlit
├── siglip_utils.py     # Chargement de SigLIP 2 et vectorisation
├── video_indexer.py    # Extraction des frames et indexation dans Chroma
├── video_retriever.py  # Recherche par texte et par image
├── whisper_utils.py    # Voix → texte → anglais (Whisper)
├── pyproject.toml
├── uv.lock
└── data/
    ├── videos/         # Vidéo d'exemple (maintenance.mp4)
    ├── frames/         # Frames extraites
    └── chroma_db/      # Index vectoriel
```

## Lancer en local

Prérequis : [uv](https://docs.astral.sh/uv/). Environ 4 Go d'espace disque (bibliothèques + modèles), et une connexion Internet au premier lancement pour télécharger SigLIP 2 (~1,5 Go) et Whisper (~1 Go).

```bash
git clone https://github.com/HayfaBouali/ragvideo.git
cd ragvideo
uv sync

# (facultatif) réindexer la vidéo
uv run python video_indexer.py

# lancer l'application complète (texte, image, voix)
uv run streamlit run app.py
```

Puis ouvrir http://localhost:8501. Pour utiliser une autre vidéo, la charger depuis la barre latérale : elle est indexée automatiquement.

Le micro n'est autorisé par le navigateur que sur `localhost` ou en `https`. Sinon, déposer un fichier audio.

## Démo en ligne : version allégée

La démo hébergée sur Streamlit Community Cloud dispose de peu de mémoire. Elle tourne donc en **mode démo** (`VIDEORAG_DEMO=1`) :

- recherche par **texte** et par **image** sur une vidéo déjà indexée ;
- **pas de recherche par la voix** (Whisper est trop gourmand) ;
- pas de chargement de vidéo ni de réindexation.

Pour tester ce mode en local :

```bash
VIDEORAG_DEMO=1 uv run streamlit run app.py
```

> L'application gratuite peut être en veille après une période d'inactivité : le premier chargement est alors plus lent, et la première recherche télécharge le modèle.

## Limites et pistes d'amélioration

- Une seule vidéo à la fois (gérer plusieurs vidéos en parallèle).
- SigLIP 2 comprend mieux l'anglais ; la traduction de Whisper-small peut être approximative.
- Générer une réponse rédigée à partir des frames retrouvées avec un modèle de langage (partie « Generation » du RAG).

## Auteure

**Hayfa Bouali**, étudiante ingénieure en génie logiciel (ESSAT, Gabès)
[GitHub](https://github.com/HayfaBouali) · [LinkedIn](https://linkedin.com/in/hayfa-bouali)