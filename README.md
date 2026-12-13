# 📡 RAG Télécom : questions-réponses sur les standards 3GPP

Système de **Retrieval-Augmented Generation (RAG)** appliqué au domaine des télécommunications. Il répond à des questions sur les standards **3GPP** (5G, Releases 15 à 17, V2X, network slicing, etc.) en s'appuyant sur un corpus documentaire de **932 pages** (PDF), et non sur les seules connaissances d'un LLM.

Le notebook compare trois approches, avec des métriques de similarité textuelle :

1. **LLM seul** (Flan-T5-base, sans contexte)
2. **RAG classique** (FAISS + embeddings + Flan-T5-large)
3. **RAG avancé** (décomposition de question + documents hypothétiques, de type HyDE)

---

## 📑 Sommaire

- [Architecture](#-architecture)
- [Configuration](#️-configuration)
- [Corpus et jeu d'évaluation](#-corpus-et-jeu-dévaluation)
- [Résultats](#-résultats)
- [Analyse](#-analyse)
- [Limites connues et améliorations](#-limites-connues-et-améliorations)
- [Perspectives d'architecture avancée](#-perspectives-darchitecture-avancée)
- [Installation et utilisation](#-installation-et-utilisation)
- [Structure du dépôt](#-structure-du-dépôt)
- [Auteur](#-auteur)

---

## 🏗️ Architecture

```mermaid
flowchart LR
    A[PDF 3GPP / UIT<br/>932 pages] --> B[Découpage<br/>chunks de 1000 car.<br/>chevauchement 300]
    B --> C[Embeddings<br/>all-mpnet-base-v2]
    C --> D[(Index FAISS)]
    Q[Question] --> E[Retriever]
    D --> E
    E -->|contexte| F[Flan-T5-large<br/>chaîne 'stuff']
    Q --> F
    F --> R[Réponse]
```

### Les trois étapes du notebook

**Étape 1 : LLM classique.** Flan-T5-base répond aux questions sans aucun contexte documentaire. Cela sert de référence (*baseline*).

**Étape 2 : RAG classique.** Le PDF est chargé, découpé en chunks, vectorisé, indexé dans FAISS, puis interrogé via `RetrievalQA` de LangChain avec Flan-T5-large.

**Étape 3 : RAG avancé.** Deux techniques sont ajoutées au RAG classique pour traiter les questions complexes :
- **Décomposition de question** : une question complexe est découpée en sous-questions, chacune répondue séparément, puis les réponses sont concaténées.
- **Documents hypothétiques (HyDE)** : le LLM génère des documents fictifs sur le sujet, ajoutés à la base vectorielle pour enrichir la recherche.

Exemple de question complexe testée : *« What is the difference between URSP rules in HPLMN and VPLMN in 5G? »*

## ⚙️ Configuration

| Composant | Choix |
|-----------|-------|
| Chargement des documents | `PyPDFLoader` (LangChain) |
| Découpage | `CharacterTextSplitter`, `chunk_size=1000`, `chunk_overlap=300` |
| Modèle d'embeddings | `sentence-transformers/all-mpnet-base-v2` (GPU) |
| Base vectorielle | FAISS, index sauvegardé localement (`faiss_index_`) |
| Retriever | `as_retriever()` avec les paramètres par défaut |
| LLM (baseline) | `google/flan-t5-base` (`num_beams=4`, `max_length=512`) |
| LLM (RAG) | `google/flan-t5-large` |
| Chaîne | `RetrievalQA`, `chain_type="stuff"` |

## 📚 Corpus et jeu d'évaluation

- **Corpus** : un PDF de **932 pages** (`uit_3gpprag.pdf`) regroupant des documents de l'UIT et du 3GPP, notamment la Recommandation UIT-R SM.1138-3 (largeur de bande nécessaire) et des spécifications techniques 3GPP.
- **Questions** : **20 questions** en anglais (rôle du 3GPP, Releases 15/16/17, V2X, URLLC, beamforming, spectre licencié ou non, network slicing, satellite/NTN, IIoT, sécurité 5G, évolution LTE vers 5G, etc.), chacune avec une **réponse de référence** rédigée manuellement.

> Le PDF n'est pas inclus dans le dépôt. Placez votre propre fichier à l'emplacement indiqué dans le notebook (voir [Installation](#-installation-et-utilisation)).

### Métriques utilisées

| Métrique | Ce qu'elle mesure |
|----------|-------------------|
| **BLEU** | Chevauchement de n-grammes avec la référence |
| **ROUGE-1 / 2 / L** | Chevauchement de mots, de bigrammes et de la plus longue sous-séquence commune |
| **BERTScore** (P / R / F1) | Similarité sémantique via des embeddings contextuels |
| **Similarité cosinus (TF-IDF)** | Similarité lexicale pondérée entre réponse et référence |

## 📊 Résultats

### Sur les 20 questions

| Métrique | LLM seul (Flan-T5-base) | RAG classique (Flan-T5-large + FAISS) |
|----------|:-----------------------:|:-------------------------------------:|
| BERTScore F1 | 0.827 | **0.834** |
| BERTScore Précision | n/c | 0.845 |
| BERTScore Rappel | n/c | 0.824 |
| ROUGE-1 (F) | 0.088 | **0.101** |
| ROUGE-2 (F) | 0.007 | **0.029** |
| ROUGE-L (F) | 0.077 | **0.088** |
| BLEU | 0.229 | non calculé |
| Cosinus TF-IDF | 0.370 (*) | 0.091 (**) |

(*) Cosinus entre les **vecteurs moyens** de toutes les réponses générées et de toutes les références.
(**) Moyenne des cosinus **question par question**.

> ⚠️ Les deux cosinus ne sont **pas calculés de la même manière** : ne les comparez pas entre eux.

### RAG avancé (une seule question complexe)

| Métrique | Valeur |
|----------|:------:|
| BERTScore Précision / Rappel / F1 | 0.897 / 0.843 / 0.869 |
| ROUGE-1 (F) | 0.241 |
| ROUGE-2 (F) | 0.143 |
| ROUGE-L (F) | 0.241 |
| Cosinus TF-IDF | 0.386 |

> ⚠️ Ces scores portent sur **une seule question**, avec une référence écrite à la main. Ils ne sont **pas comparables** aux résultats sur 20 questions ci-dessus et ne permettent pas de conclure que le RAG avancé est meilleur.

### Exemples de réponses du RAG classique

| Question | Réponse générée |
|----------|-----------------|
| Who are the Organizational Partners of 3GPP? | *3GPP Organizational Partners' Publications Offices* |
| How does 3GPP Release 16 enhance Critical Communications? | *Ultra Reliable Low Latency Communication and Highly Reliable Low Latency Communication* |
| What is the process for retrieving further information about the features introduced in 3GPP Release 16? | *3GPP Ultimate web site* |
| What is the primary focus of 3GPP Release 15? | *Feature* |

## 🔍 Analyse

- **Le RAG ancre les réponses dans le corpus.** Des réponses comme « 3GPP Ultimate web site » ou « Ultra Reliable Low Latency Communication… » sont extraites des documents, ce qui montre que la récupération fonctionne.
- **Gain modeste sur les métriques.** BERTScore F1 passe de 0.827 à 0.834 et ROUGE-2 de 0.007 à 0.029. L'écart est faible et mesuré sur 20 questions, sans répétition ni test de significativité.
- **Les scores lexicaux restent bas.** Flan-T5 produit des réponses **très courtes** (quelques mots, parfois un seul comme « Feature »), alors que les références sont des phrases complètes. ROUGE, BLEU et le cosinus TF-IDF pénalisent alors fortement, même quand la réponse est pertinente. BERTScore, plus sémantique, est plus indulgent.
- **Qualité inégale des réponses.** Certaines sont exactes mais incomplètes, d'autres hors sujet (par exemple la question sur le spectre licencié ou non obtient un fragment sans rapport). Les limites de Flan-T5 et du découpage en chunks de caractères y contribuent.

## 🔮 Perspectives d'architecture avancée

Au-delà des corrections ci-dessus, des optimisations sont envisagées pour faire évoluer ce système vers une architecture RAG plus robuste. Elles sont **à l'état de conception** : seule la technique HyDE a été prototypée dans le notebook (voir ses limites plus haut).

| Optimisation | Principe | Apport attendu |
|--------------|----------|----------------|
| **Multi-Query Retrieval** | Reformuler la question en plusieurs variantes, interroger l'index pour chacune, puis fusionner les passages récupérés. | Meilleure couverture des passages pertinents, moins de dépendance à la formulation de la question. |
| **HyDE** (*Hypothetical Document Embeddings*) | Faire générer par le LLM un document hypothétique qui répond à la question, puis chercher avec son embedding. | Rapprocher le vocabulaire de la question de celui des spécifications techniques. |
| **Double indexation hybride** (vectorielle et graphe) | Combiner l'index FAISS (similarité sémantique) avec un graphe de connaissances (entités et relations : Releases, fonctions réseau, procédures). | Répondre aux questions qui relient plusieurs notions, comme la comparaison des règles URSP entre HPLMN et VPLMN. |
| **Routage de requêtes** | Orienter chaque question vers l'index le plus adapté (vectoriel, graphe ou les deux) selon son type. | Éviter d'interroger tous les index pour chaque question et améliorer la précision. |
| **Fine-tuning** | Adapter le modèle de génération (et/ou le modèle d'embeddings) au vocabulaire télécom et 3GPP. | Réponses plus complètes et mieux formulées, un point faible des réponses actuelles. |
| **Scoring de confiance** | Associer à chaque réponse un score indiquant si elle est bien soutenue par les passages récupérés. | Signaler les réponses peu fiables plutôt que de les présenter comme certaines. |

## 🚀 Installation et utilisation

Le notebook est conçu pour **Google Colab avec GPU**.

```bash
pip install evaluate torch transformers rouge-score sacrebleu bert-score rouge nltk
pip install faiss-gpu pypdf sentence-transformers sentencepiece datasets
pip install -U langchain langchain-community
```

1. Ouvrir `RAG_Telecom.ipynb` dans Google Colab et activer un GPU.
2. Déposer votre PDF sur Google Drive et adapter le chemin dans le notebook :
   ```python
   pdf_path = '/content/drive/My Drive/uit_3gpprag.pdf'
   ```
3. Exécuter les cellules dans l'ordre (étape 1, puis 2, puis 3).

**Remarques :**
- Le notebook a été exécuté avec Python 3.10, PyTorch 2.5.1 (CUDA 12.1) et Transformers 4.47.1. Avec des versions récentes de LangChain, certains imports (`langchain.document_loaders`, `langchain.embeddings`, `langchain.vectorstores`, `langchain.llms`) sont déplacés vers `langchain_community` et doivent être adaptés.
- `FAISS.load_local(..., allow_dangerous_deserialization=True)` n'est sûr que pour un index que vous avez créé vous-même : ne chargez jamais un index provenant d'une source inconnue.

## 📁 Structure du dépôt

```
.
├── RAG_Telecom.ipynb   # Notebook complet (baseline, RAG classique, RAG avancé)
└── README.md
```

## 👤 Auteur

**Mouhamed NGOM**

<!-- Ajoutez ici vos liens : LinkedIn, e-mail, etc. -->
