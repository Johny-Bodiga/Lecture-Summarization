
from transformers import pipeline

text = '''
Machine learning is a branch of artificial intelligence that focuses on building systems that learn from data instead of being explicitly programmed.
These systems improve automatically through experience. There are three major types of machine learning: supervised learning, unsupervised learning, and reinforcement learning.

Supervised learning uses labeled data to train models to predict outputs from inputs. Unsupervised learning works with unlabeled data to discover hidden patterns such as clustering using K-means.
'''

summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

summary = summarizer(text, max_length=80, min_length=25)

print(summary)
