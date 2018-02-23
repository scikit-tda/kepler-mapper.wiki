### Table of Contents
- **[Simple Example](#Simple-Example)**
- **[Installing](#Installing)**
- **[Reference](#Reference)**
  - [Initialize KeplerMapper](#Initialize-KeplerMapper)
  - [Projecting Data](#Projecting-Data)
  - [Mapping Data](#Mapping-Data)
  - [Visualizing Graph](#Visualizing-Graph)
- **[Cases](#Reference)**
  - [3D Point Cloud data](#)
  - [Anomaly Detection](#)
  - [Word Vectors](#)
  - [Customer Segmentation](#)
  - [NLP](#)
  - [Algorithmic Information Theory](#)
- **[Theory](#)**
- **[Uses & Mentions](#)**
- **[References](#)**
- **[Cite](#)**

# Reference

## Initialize KeplerMapper
```
import kmapper as km

mapper = km.KeplerMapper(verbose=0)
```
Parameter|Description
---|---
verbose| *int* : level of verbosity.

## Projecting Data

Parameter|Description
---|---
X_inverse| *NumPy array* : <br>&nbsp;&nbsp;&nbsp;&nbsp;Original data to project. Required.
projection| *string* or <br> *list of int* or <br>*sklearn* estimator with `.fit_transform()` :<br>&nbsp;&nbsp;&nbsp;&nbsp;Use any string from `["sum"]` Default = "sum".

### Examples
```Python
# Project by taking the first dimension and third dimension
X_projected = mapper.fit_transform(X_inverse,
    projection=[0,2])

# Project by taking the sum of row values
X_projected = mapper.fit_transform(X_inverse,
    projection="sum")

# Do not scale the projection (default is minmax-scaling)
X_projected = mapper.fit_transform(X_inverse,
    scaler=None)

# Project by standard-scaled summed distance to 5 nearest neighbors
X_projected = mapper.fit_transform(X_inverse,
    projection="knn_distance_5",
    scaler=sklearn.preprocessing.StandardScaler())

# Project by first two PCA components
X_projected = mapper.fit_transform(X_inverse,
    projection=sklearn.decomposition.PCA())

# Project by first three UMAP components
X_projected = mapper.fit_transform(X_inverse,
    projection=umap.UMAP(n_components=3))

# Project by L2-norm on squared Pearson distance matrix
X_projected = mapper.fit_transform(X_inverse,
    projection="l2norm",
    distance_matrix="pearson")

# Mix and match different projections
X_projected = np.c_[
    mapper.fit_transform(X_inverse, projection=sklearn.decomposition.PCA()),
    mapper.fit_transform(X_inverse, projection="knn_distance_5")]

# Stack / chain projections
# raw text -> tfidf -> random pca 100d -> umap 2d
X_projected = mapper.fit_transform(
    mapper.fit_transform(sklearn.TfidfVectorizer().fit_transform(X_inverse),
                         projection=sklearn.decomposition.RandomizedPCA(100)),
    projection = umap.UMAP(2))

# Creating a custom anomaly score projection
model = sklearn.ensemble.IsolationForest()
model.fit(X_inverse)
X_projected = model.decision_function(X_inverse).reshape((X_inverse.shape[0],1))
```

## Mapping Data

### Examples
```Python
# Default mapping.
graph = mapper.map(X_projected, X_inverse)

# Apply clustering on the projection instead of on inverse X
graph = mapper.map(X_projected)

# Use 20 cubes/intervals per projection dimension, with a 50% overlap
graph = mapper.map(X_projected, X_inverse, n_cubes=20, perc_overlap=0.5)

# Use multiple different cubes/intervals per projection dimension, 
# And vary the overlap
graph = mapper.map(X_projected, X_inverse,
    coverer=km.cover.MultiScaleCubical(n_cubes=[10,20,5],
                                       perc_overlap=[0.1,0.2,0.5]))

# Use KMeans with 2 clusters
graph = mapper.map(X_projected, X_inverse,
    clusterer=sklearn.cluster.KMeans(2))

# Use DBSCAN with "cosine"-distance
graph = mapper.map(X_projected, X_inverse,
    clusterer=sklearn.cluster.DBSCAN(metric="cosine"))

# Use HDBSCAN as the clusterer
graph = mapper.map(X_projected, X_inverse,
    clusterer=hdbscan.HDBSCAN())

# Parametrize the nerve of the covering
graph = mapper.map(X_projected, X_inverse,
    nerve=km.nerve.GraphNerve(min_intersection=3))

```

## Visualizing Graph

### Examples
```Python

# Basic creation of a `.html` file at `kepler-mapper-output.html`
html = mapper.visualize(graph, path_html="kepler-mapper-output.html")

# Jupyter Notebook support
from kmapper import jupyter
jupyter.display(path_html="kepler-mapper-output.html")

# Customizing the output text
html = mapper.visualize(graph, path_html="kepler-mapper-output.html",
    title="Fashion MNIST with UMAP",
    custom_meta=[("Description", "A short description."),
                 ("Cluster", "HBSCAN()")])

# Customizing the tooltips with binary target variables
X, y = split_data(df)
html = mapper.visualize(graph, path_html="kepler-mapper-output.html",
    title="Fashion MNIST with UMAP",
    custom_tooltips=y)

# Customizing the tooltips with html-strings: locally stored images of an image dataset
html = mapper.visualize(graph, path_html="kepler-mapper-output.html",
    title="Fashion MNIST with UMAP",
    custom_tooltips=np.array(["<img src='img/%s.jpg'>"%i for i in range(inverse_X.shape[0])])

```