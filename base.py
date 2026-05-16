import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage

# laod data

iris = load_iris()

df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = iris.target

print(df.head())

df = df.drop('species', axis=1)

print(df.head())

# scaled data
scaler = StandardScaler()
scaled_data = scaler.fit_transform(df)

'''


Features have different ranges:

sepal length
sepal width
petal length
petal width

Without scaling:
larger-value features dominate clustering.

'''

'''


KMeans is a centroid-based clustering algorithm.

Steps:

Choose number of clusters K
Randomly initialize centroids
Assign each point to nearest centroid
Recalculate centroids
Repeat until convergence
Why Suitable for Iris?

Because:

Iris naturally has 3 flower groups
numeric structured dataset
compact cluster formation
efficient and simple

'''

kmeans = KMeans(n_clusters=3, random_state=42)
kmeans_labels = kmeans.fit_predict(scaled_data)

df['KMeans_Cluster'] = kmeans_labels


plt.figure(figsize=(8,6))

plt.scatter(
    scaled_data[:,0],
    scaled_data[:,1],
    c=kmeans_labels
)

# plt.xlabel("Sepal Length")
# plt.ylabel("Sepal Width")
# plt.title("KMeans Clustering")
# plt.show()

# Hierarchical Clustering

'''


Hierarchical clustering creates nested clusters.

Two approaches:

Agglomerative (bottom-up)
Divisive (top-down)

Commonly used:
Agglomerative clustering.

Steps:

Treat each point as separate cluster
Merge closest clusters
Repeat until desired clusters remain
Why Suitable for Iris?

Because:

no need for random centroid initialization
good for small datasets
reveals hierarchical relationships
dendrogram helps visualize cluster formation


'''


plt.figure(figsize=(10,6))

dendrogram(linkage(scaled_data, method='ward'))

# plt.title("Dendrogram")
# plt.xlabel("Data Points")
# plt.ylabel("Distance")
# plt.show()


hc = AgglomerativeClustering(n_clusters=3)
hc_labels = hc.fit_predict(scaled_data)


df['Hierarchical_Cluster'] = hc_labels


# plt.figure(figsize=(8,6))
#
# plt.scatter(
#     scaled_data[:,0],
#     scaled_data[:,1],
#     c=hc_labels
# )
#
# plt.xlabel("Sepal Length")
# plt.ylabel("Sepal Width")
# plt.title("Hierarchical Clustering")
# plt.show()


# Compare Cluster Counts
print(df['KMeans_Cluster'].value_counts()) # k means
print(df['Hierarchical_Cluster'].value_counts()) # hierarchical


'''


KMeans
How it works
centroid-based clustering
iterative optimization
minimizes within-cluster distance
Why suitable
Iris has natural grouping
fast and efficient
numeric features
Hierarchical Clustering
How it works
merges closest clusters step by step
creates tree structure (dendrogram)
Why suitable
interpretable
no centroid randomness
ideal for smaller datasets
Expected Output

KMeans and hierarchical clustering should form approximately 3 groups.

Because Iris contains:

Setosa
Versicolor
Virginica

Though clustering doesn't use labels, similar grouping appears.
'''