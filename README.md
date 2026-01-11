VAE for Hybrid Language Music Clustering
Course: Neural Networks


Project Overview
This project implements a comprehensive unsupervised learning pipeline using Variational Autoencoders (VAE) for clustering hybrid language music tracks (English + Bangla). The implementation includes three difficulty levels:

Easy Task: Basic VAE with MFCC features
Medium Task: Convolutional VAE with spectrograms
Hard Task: Beta-VAE with disentangled representations


Dataset Source: https://www.kaggle.com/datasets/54cc6c22b355f1e7b55dc72cf9c1cc45c1587bbfca807d240537a54b6727df7b/data

(skipped data Audio part to add in repository, will add later, since large file)

Installation Prerequisites:
Python 3.8+
CUDA-compatible GPU (optional, but recommended)

Set Up:
# Clone the repository
git clone <your-repo-url>
cd vae-music-clustering

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt




Run Test File:
python  quick_test


Run Individual Tasks: 

# Easy Task: Basic VAE + K-Means
python easy_task.py

# Medium Task: Convolutional VAE + Multiple Clustering Methods
python medium_task.py

# Hard Task: Beta-VAE with Disentangled Representations
python hard_task.py

# Language Clustering: English vs Bangla Separation
python language_clustering_task.py

Run each cell in exploratory.py