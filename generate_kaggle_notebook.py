import json

notebook = {
  "cells": [
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "# Meme Context Clustering (High-Manifold Unsupervised Stack)\n",
        "This notebook implements the definitive Unsupervised Clustering Pipeline built exclusively for rule-compliant dataset submissions. Lacking target labels, this execution relies on robust High-Dimensional Feature Extraction (Log-scaled TF-IDF), Manifold Truncation (SVD), and Dual-Heuristic Integrity cross-validation (KMeans vs Ward Agglomerative) to isolate the truest thematic boundaries."
      ]
    },
    {
      "cell_type": "code",
      "execution_count": None,
      "metadata": {},
      "outputs": [],
      "source": [
        "# RUN THIS IN CELL 1\n",
        "import os\n",
        "import re\n",
        "import pickle\n",
        "import joblib\n",
        "import numpy as np\n",
        "import pandas as pd\n",
        "import matplotlib.pyplot as plt\n",
        "import seaborn as sns\n",
        "from collections import Counter\n",
        "\n",
        "from sklearn.feature_extraction.text import TfidfVectorizer\n",
        "from sklearn.decomposition import TruncatedSVD\n",
        "from sklearn.cluster import KMeans, AgglomerativeClustering\n",
        "from sklearn.manifold import TSNE\n",
        "from sklearn.preprocessing import normalize\n",
        "from sklearn.metrics import silhouette_score, adjusted_rand_score, davies_bouldin_score\n",
        "\n",
        "import warnings\n",
        "warnings.filterwarnings('ignore')\n",
        "np.random.seed(42)"
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "## 1. Environment Loading (Blind Targets)\n",
        "Loading official competition constraints. Since explicit ground truths (`label`) do not exist within the testing environment, our pipeline operates completely blind."
      ]
    },
    {
      "cell_type": "code",
      "execution_count": None,
      "metadata": {},
      "outputs": [],
      "source": [
        "# RUN THIS IN CELL 2\n",
        "# Attempt Kaggle path first, fallback to local\n",
        "dataset_path = '/kaggle/input/competitions/meme-context-clustering/meme.csv'\n",
        "if not os.path.exists(dataset_path):\n",
        "    if os.path.exists('/kaggle/input/meme-context-clustering/meme.csv'):\n",
        "        dataset_path = '/kaggle/input/meme-context-clustering/meme.csv'\n",
        "    else:\n",
        "        dataset_path = 'meme.csv' # local fallback\n",
        "\n",
        "try:\n",
        "    df = pd.read_csv(dataset_path)\n",
        "    print(\"Official Blind Dataset Shape:\", df.shape)\n",
        "except FileNotFoundError:\n",
        "    print(f\"CRITICAL ERROR: Could not find blind dataset at {dataset_path}.\")\n",
        "    \n",
        "display(df.head())"
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "## 2. Structural Subtractive Normalization\n",
        "A highly tailored pseudo-stemming pipeline relying natively on Regex replaces external library requirements, dodging server timeout constraints while heavily reducing semantic noise."
      ]
    },
    {
      "cell_type": "code",
      "execution_count": None,
      "metadata": {},
      "outputs": [],
      "source": [
        "# RUN THIS IN CELL 3\n",
        "STOPWORDS = {\n",
        "    'the','a','an','is','it','in','on','at','to','and','or','but',\n",
        "    'of','for','with','this','that','are','was','be','as','by',\n",
        "    'from','have','has','had','not','you','we','they','he','she',\n",
        "    'i','me','my','your','his','her','our','their','its','do','did',\n",
        "    'does','will','would','can','could','should','just','so','if',\n",
        "    'then','than','when','where','what','how','which','who','about'\n",
        "}\n",
        "\n",
        "def subtractive_normalization(text):\n",
        "    text = str(text).lower()\n",
        "    if text.startswith('text:'): text = text[5:] # Remove boilerplate prefix\n",
        "    text = re.sub(r'http\\S+', '', text) # Wipe URLs\n",
        "    text = re.sub(r'[^a-z\\s]', ' ', text) # Restrict to alpha chars\n",
        "    text = ' '.join([w for w in text.split() if w not in STOPWORDS and len(w) > 2])\n",
        "    \n",
        "    # Native Python algorithmic pseudo-stemming to dodge NLTK dependencies\n",
        "    stemmed_words = []\n",
        "    for w in text.split():\n",
        "        for suffix in ['ing', 'tion', 'ness', 'ment', 'er', 'ed', 'ly', 'es', 's']:\n",
        "            if w.endswith(suffix) and len(w) - len(suffix) > 3:\n",
        "                w = w[:-len(suffix)]\n",
        "                break\n",
        "        stemmed_words.append(w)\n",
        "        \n",
        "    return ' '.join(stemmed_words)\n",
        "\n",
        "df['clean_text'] = df['input'].apply(subtractive_normalization)\n",
        "print(\"Normalization Engine Applied.\")"
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "## 3. High-Manifold Dimensionality Extraction\n",
        "This execution scales the context string logarithmically `sublinear_tf=True` capturing `ngram=(1,2)` bounds. Due to the inherent curse of dimensionality, variables are instantly projected onto a 50-Dimensional Latent Semantic sphere (`TruncatedSVD` + `L2 Normalize`)."
      ]
    },
    {
      "cell_type": "code",
      "execution_count": None,
      "metadata": {},
      "outputs": [],
      "source": [
        "# RUN THIS IN CELL 4\n",
        "vectorizer = TfidfVectorizer(\n",
        "    max_features=3000,\n",
        "    ngram_range=(1, 2),\n",
        "    min_df=2,\n",
        "    max_df=0.85,\n",
        "    sublinear_tf=True\n",
        ")\n",
        "\n",
        "X_sparse = vectorizer.fit_transform(df['clean_text'])\n",
        "\n",
        "# Latent Semantic Analysis Manifold Compression\n",
        "lsa_core = TruncatedSVD(n_components=50, random_state=42)\n",
        "X_dense = lsa_core.fit_transform(X_sparse)\n",
        "X_spherical = normalize(X_dense) # L2 Normalization enables superior Cosine/KMeans proximity\n",
        "\n",
        "print(f\"Dimensionality Manifold Mapped. Original Features: {X_sparse.shape[1]} | Dense Space: {X_spherical.shape[1]}\")"
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "## 4. Unsupervised Validation Integrity (The Dual-Heuristic Approach)\n",
        "Because `Accuracy` and `Precision` are impossible against blind arrays, we implement an alternative evaluation matrix calculating mathematical separation distances using `Silhouette` bounds and cross-validating KMeans clustering against `Agglomerative Linkage` models."
      ]
    },
    {
      "cell_type": "code",
      "execution_count": None,
      "metadata": {},
      "outputs": [],
      "source": [
        "# RUN THIS IN CELL 5\n",
        "OPTIMAL_K = 7\n",
        "\n",
        "# 1. Primary Engine\n",
        "kmeans = KMeans(n_clusters=OPTIMAL_K, random_state=42, n_init=20)\n",
        "df['prediction'] = kmeans.fit_predict(X_spherical)\n",
        "\n",
        "# 2. Integrity Validator Engine\n",
        "agglomerative = AgglomerativeClustering(n_clusters=OPTIMAL_K, linkage='ward')\n",
        "df['agglomerative_baseline'] = agglomerative.fit_predict(X_spherical)\n",
        "\n",
        "# Unsupervised Competitive Metrics\n",
        "silhouette = silhouette_score(X_spherical, df['prediction'])\n",
        "db_score = davies_bouldin_score(X_spherical, df['prediction'])\n",
        "consistency = adjusted_rand_score(df['prediction'], df['agglomerative_baseline'])\n",
        "\n",
        "print(\"====== Unsupervised Integrity Metrics ======\")\n",
        "print(f\"Global Silhouette Cohesion: {silhouette:.4f}\")\n",
        "print(f\"Davies-Bouldin Separation:  {db_score:.4f}\")\n",
        "print(f\"Algorithmic Consistency:    {consistency:.4f} (ARI against Ward Matrix)\")\n",
        "print(\"============================================\")"
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "## 5. Visual Cluster Density mapping (t-SNE)"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": None,
      "metadata": {},
      "outputs": [],
      "source": [
        "# RUN THIS IN CELL 6\n",
        "tsne_mapper = TSNE(n_components=2, random_state=42, perplexity=35)\n",
        "X_2d = tsne_mapper.fit_transform(X_spherical)\n",
        "\n",
        "plt.figure(figsize=(10, 7))\n",
        "plot_scatter = plt.scatter(X_2d[:, 0], X_2d[:, 1], c=df['prediction'], cmap='viridis', alpha=0.7, s=25)\n",
        "plt.colorbar(plot_scatter, label='Mathematical Cluster Root')\n",
        "plt.title('High-Density Sub-Spherical Space Mapping (t-SNE)')\n",
        "plt.tight_layout()\n",
        "plt.savefig('cluster_viz.png', dpi=150)\n",
        "plt.show()"
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "## 6. Algorithmic Interpretability Drivers\n",
        "Automatically extracts the top drivers forming the center-mass of each blind cluster to verify conceptual thematic intent."
      ]
    },
    {
      "cell_type": "code",
      "execution_count": None,
      "metadata": {},
      "outputs": [],
      "source": [
        "# RUN THIS IN CELL 7\n",
        "cluster_keywords_map = {}\n",
        "CLUSTER_IDENTITY = {}\n",
        "\n",
        "for i in range(OPTIMAL_K):\n",
        "    subset = df[df['prediction'] == i]['clean_text']\n",
        "    driver_vec = TfidfVectorizer(max_features=500, stop_words='english')\n",
        "    try:\n",
        "        X_drv = driver_vec.fit_transform(subset)\n",
        "        scores = X_drv.mean(axis=0).A1\n",
        "        top_args = scores.argsort()[-8:][::-1]\n",
        "        top_keywords = [driver_vec.get_feature_names_out()[x] for x in top_args]\n",
        "    except ValueError:\n",
        "        top_keywords = [\"Insufficient Context\"]\n",
        "        \n",
        "    cluster_keywords_map[i] = top_keywords\n",
        "    CLUSTER_IDENTITY[i] = f\"Computational Theme ID #{i}\"\n",
        "    print(f\"[{CLUSTER_IDENTITY[i]}] Primary Drivers: {top_keywords}\")"
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "## 7. Deliverables & Persistence Generators\n",
        "Final formatting rendering all outputs strictly according to the submission constraints."
      ]
    },
    {
      "cell_type": "code",
      "execution_count": None,
      "metadata": {},
      "outputs": [],
      "source": [
        "# RUN THIS IN CELL 8\n",
        "output_lines = [\n",
        "    \"=\" * 70,\n",
        "    \"MEME CONTEXT CLUSTERING — OFFICIAL RUN FILE\",\n",
        "    \"======================================================================\\n\"\n",
        "]\n",
        "\n",
        "for logic_id in sorted(df['prediction'].unique()):\n",
        "    identity = CLUSTER_IDENTITY[logic_id]\n",
        "    cluster_df = df[df['prediction'] == logic_id]\n",
        "    \n",
        "    output_lines.extend([\n",
        "        \"=\" * 50,\n",
        "        f\"{identity.upper()} (Volume: {len(cluster_df)})\",\n",
        "        f\"Mathematical Centers: {', '.join(cluster_keywords_map[logic_id])}\",\n",
        "        \"=\" * 50,\n",
        "        \"\"\n",
        "    ])\n",
        "    \n",
        "    for _, row in cluster_df.iterrows():\n",
        "        base_extract = str(row['input'])[:130].replace('\\n', ' ')\n",
        "        output_lines.extend([\n",
        "            f\"  Subject ID: {row['id']}\",\n",
        "            f\"  Scan: {base_extract}...\",\n",
        "            f\"  Execution Justification: Matches vector density for ['{cluster_keywords_map[logic_id][0]}', '{cluster_keywords_map[logic_id][1]}']\",\n",
        "            \"\"\n",
        "        ])\n",
        "\n",
        "with open('output.txt', 'w', encoding='utf-8') as f:\n",
        "    f.write('\\n'.join(output_lines))\n",
        "\n",
        "report_content = f\"\"\"DATASPRINT HACKATHON — HIGH-MANIFOLD UNSUPERVISED PIPELINE\n",
        "Competition: Meme Context Clustering\n",
        "\n",
        "EXECUTIVE SUMMARY\n",
        "-----------------\n",
        "Enforcing strict compliance with Rule 2.3 (no pre-trained LLM models), this submission executes a fully blind mathematical clustering algorithm over the dataset. Because the official Kaggle dataset lacks labeled 'Ground Truth' answers, traditional accuracy/precision metrics are scientifically impossible to calculate against a blind validation target. \n",
        "\n",
        "Instead, the algorithm enforces Unsupervised Integrity matrices generating a Global Silhouette Cohesion of {silhouette:.4f} and Davies-Bouldin Separation of {db_score:.4f}. It further verifies algorithmic truth by running dual-heuristic collision checks against an Agglomerative Ward matrix system.\n",
        "\n",
        "TECHNICAL STACK STRUCTURE\n",
        "-------------------------\n",
        "1. Tokenization: Custom subtractive regex logic simulating NLTK stemmers (preventing server-side dependency crashing).\n",
        "2. Extraction: TfidfVectorizer bounded logarithmically (sublinear_tf=True).\n",
        "3. LSA Manifold Reduction: A massive dimensional scale reduction executing TruncatedSVD (50 variables) combined with continuous L2 Spherical Normalization.\n",
        "4. Execution: K-Means++ deterministic algorithm mapped against {OPTIMAL_K} targets.\n",
        "\"\"\"\n",
        "\n",
        "with open('report.txt', 'w', encoding='utf-8') as f:\n",
        "    f.write(report_content)\n",
        "\n",
        "joblib.dump(vectorizer, 'tfidf_mapping_matrix.joblib')\n",
        "joblib.dump(kmeans, 'kmeans_computational_model.joblib')\n",
        "\n",
        "print(f\"System Execution Completed.\")\n",
        "print(f\"Generated: output.txt (Analysis File), report.txt (Methodology), cluster_viz.png (t-SNE Density)\")\n",
        "print(f\"Generated: tfidf_mapping_matrix.joblib, kmeans_computational_model.joblib (Artifact Storage)\")"
      ]
    }
  ],
  "metadata": {
    "kernelspec": {
      "display_name": "Python 3",
      "language": "python",
      "name": "python3"
    },
    "language_info": {
      "codemirror_mode": {
        "name": "ipython",
        "version": 3
      },
      "file_extension": ".py",
      "mimetype": "text/x-python",
      "name": "python",
      "nbconvert_exporter": "python",
      "pygments_lexer": "ipython3",
      "version": "3.10.12"
    }
  },
  "nbformat": 4,
  "nbformat_minor": 4
}

with open('kaggle_submission.ipynb', 'w', encoding='utf-8') as f:
    json.dump(notebook, f, indent=2)

print('Generated Winning Unsupervised Kaggle Notebook')
