[![PyPI version](https://badge.fury.io/py/kmapper.svg)](https://badge.fury.io/py/kmapper)
[![Build Status](https://travis-ci.org/MLWave/kepler-mapper.svg?branch=master)](https://travis-ci.org/MLWave/kepler-mapper)
[![Codecov](https://codecov.io/gh/mlwave/kepler-mapper/branch/master/graph/badge.svg)](https://codecov.io/gh/mlwave/kepler-mapper)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.1054444.svg)](https://doi.org/10.5281/zenodo.1054444)
# KeplerMapper <img align="right" width="40" height="40" src="http://i.imgur.com/axOG6GJ.jpg">

> Nature uses as little as possible of anything. - Johannes Kepler

This is a class containing a mapping algorithm in Python. KeplerMapper can be used for
visualization of high-dimensional data and 3D point cloud data.

KeplerMapper employs approaches based on the MAPPER algorithm (Singh et al.) as first
described in the paper "Topological Methods for the Analysis of High Dimensional
Data Sets and 3D Object Recognition".

KeplerMapper re-uses and supports Scikit-Learn API-compatible cluster, projection, and scaling algorithms.

### Table of Contents
- **[Usage](#Simple-Example)**
- **[Installation](#Installing)**
- **[Documentation](#Documentation)**
  - [Initialize KeplerMapper](#Initialize-KeplerMapper)
  - [Projecting Data](#Projecting-Data)
  - [Mapping Data](#Mapping-Data)
  - [Visualizing Graph](#Visualizing-Graph)
- **[Application](#Reference)**
  - [3D Point Cloud data](#)
  - [Anomaly Detection](#)
  - [Word Vectors](#)
  - [Customer Segmentation](#)
  - [NLP](#)
  - [Algorithmic Information Theory](#)
- **[Theory](#)**
  - [Topology](#)
  - [Topological Data Analysis](#)
  - [Mapper](#)
- **[Uses & Mentions](#)**
- **[References](#)**
- **[Cite](#)**

## Usage
KeplerMapper adopts the scikit-learn API as much as possible, so it should feel very familiar to anyone who has used these libraries.
```Python
# Import the class
import kmapper as km

# Some sample data
from sklearn import datasets
data, labels = datasets.make_circles(n_samples=5000, noise=0.03, factor=0.3)

# Initialize
mapper = km.KeplerMapper(verbose=1)

# Fit to and transform the data
projected_data = mapper.fit_transform(data, projection=[0,1]) # X-Y axis

# Create dictionary called 'graph' with nodes, edges and meta-information
graph = mapper.map(projected_data, data, nr_cubes=10)

# Visualize it
html = mapper.visualize(graph, path_html="make_circles_keplermapper_output.html",
                 title="make_circles(n_samples=5000, noise=0.03, factor=0.3)")
```
Outputs the html-file:
![KeplerMapper Graph Output](https://i.imgur.com/CjUd2Of.png)

See a [live demo](#).

## Installation
Install KeplerMapper with pip:

```
pip install kmapper
```

To install from source:
```
git clone https://github.com/MLWave/kepler-mapper
cd kepler-mapper
pip install -e .
```
KeplerMapper requires:

  - Python (>= 2.7 or >= 3.3)
  - Scikit-learn (with its dependancies: NumPy, SciPy)

Running some of the examples requires:

  - matplotlib

Visualizations load external resources:

  - Roboto Webfont (Google)
  - D3.js (Mike Bostock et al.)

To run the tests:

```
pytest ./
```

## Documentation

### Initialize KeplerMapper
#### Default usage
```Python
import kmapper as km

mapper = km.KeplerMapper(verbose=0)
```
Parameter|Description
---|---
verbose| *int* :<br><br>&nbsp;&nbsp;&nbsp;&nbsp;level of verbosity between 0-2.<br><br>&nbsp;&nbsp;&nbsp;&nbsp;Default = `0`.

### Projecting Data

#### Default usage
```Python
X_projected = mapper.fit_transform(X_inverse,
                                   projection="sum",
                                   scaler=sklearn.preprocessing.MinMaxScaler(),
                                   distance_matrix=False)
```
Parameter|Description
---|---
X_inverse| *NumPy array* : <br><br>&nbsp;&nbsp;&nbsp;&nbsp;Original data to project. Needs to have shape (n,m) where `n` is the number of rows, and `m` is the number of dimensions. Required.
projection| *list of int* or <br>*str* or <br>*class* sklearn estimator with `.fit_transform()` :<br><br>&nbsp;&nbsp;&nbsp;&nbsp;List of dimension indices. A list with the index of the dimension(s) you want to use for projection.<br><br>&nbsp;&nbsp;&nbsp;&nbsp;Use any string from `["sum", "mean", "median", "max", "min", "std", "dist_mean", "l2norm", "knn_distance_n"]`. If using `knn_distance_n` write the number of desired neighbors in place of `n`: `knn_distance_5` for summed distances to 5 nearest neighbors.<br><br>&nbsp;&nbsp;&nbsp;&nbsp;sklearn-API estimator with `.fit_transform()`. For instance `sklearn.manifold.TSNE()` or `sklearn.decomposition.PCA()` or `sklearn.feature_extraction.text.TFIDFVectorizer()` or `umap.UMAP()`<br><br>&nbsp;&nbsp;&nbsp;&nbsp;Default = `"sum"`.|
scaler| *None* or<br>*class* sklearn estimator with `.fit_transform()` :<br><br>&nbsp;&nbsp;&nbsp;&nbsp; Scaler/transformer to be applied after the projection. Use `None` to do no scaling.<br><br>&nbsp;&nbsp;&nbsp;&nbsp;Default = `sklearn.preprocessing.MinMaxScaler()`.|
distance_matrix| *bool* or<br>*str* : <br><br>&nbsp;&nbsp;&nbsp;&nbsp;You can turn the data into a squared distance matrix, before applying the projection. Pick any distance metric from `["braycurtis", "canberra", "chebyshev", "cityblock", "correlation", "cosine", "dice", "euclidean", "hamming", "jaccard", "kulsinski", "mahalanobis", "matching", "minkowski", "rogerstanimoto", "russellrao", "seuclidean", "sokalmichener", "sokalsneath", "sqeuclidean", "yule"]` or use `False` to not create a distance matrix.<br><br>&nbsp;&nbsp;&nbsp;&nbsp;Default = `False`|

Returns|Description
---|---
X_projected | *NumPy array* : <br><br>&nbsp;&nbsp;&nbsp;&nbsp;A NumPy array with the output from the projection function. Shape is (n,m) where `n` is the number of rows and `m` is the dimensionality of the projection.

#### Examples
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

# Stack / chain projections. You could do this manually, 
# or pipeline with `.pipeline()`. Works the same as `.fit_transform()`,
# but accepts lists. f(raw text) -> f(tfidf) -> f(isomap 100d) -> f(umap 2d)
projected_X = mapper.pipeline(X,
                              projections=[TfidfVectorizer(analyzer="char",
                                                           ngram_range=(1,6),
                                                           max_df=0.93,
                                                           min_df=0.03),
                                           manifold.Isomap(n_components=100,
                                                           n_jobs=-1),
                                           umap.UMAP(n_components=2,
                                                     random_state=1)],
                              scalers=[None,
                                       None,
                                       preprocessing.MinMaxScaler()],
                              distance_matrices=[False,
                                                 False,
                                                 False])

# Creating a custom anomaly score projection
model = sklearn.ensemble.IsolationForest()
model.fit(X_inverse)
X_projected = model.decision_function(X_inverse).reshape((X_inverse.shape[0],1))
```

### Mapping Data

#### Default usage
```Python
graph = mapper.map(X_projected,
                   inverse_X=None,
                   nr_cubes=10,
                   perc_overlap=0.1,
                   clusterer=sklearn.cluster.DBSCAN())
```
Parameter|Description
---|---
X_projected|*NumPy array* : <br><br>&nbsp;&nbsp;&nbsp;&nbsp;The output from `mapper.fit_transform()`. An (n,m)-shaped NumPy array where `n` is the number of rows, and `m` is the dimensionality of the projection.|
inverse_X|*None* or<br>*NumPy array* : <br><br>&nbsp;&nbsp;&nbsp;&nbsp;If `None` apply clustering on the projection (suffer projection loss).<br><br>&nbsp;&nbsp;&nbsp;&nbsp;Else use an (n,m)-shaped NumPy array with the original data/inverse image.<br><br>&nbsp;&nbsp;&nbsp;&nbsp;Default = `None`.|
nr_cubes|*int* : <br><br>&nbsp;&nbsp;&nbsp;&nbsp;The number of hypercubes per dimension to cover the projection with. Use a higher number for a higher resolution.
perc_overlap|*float* : <br><br>&nbsp;&nbsp;&nbsp;&nbsp;Percentage of overlap "between" neighboring hypercubes. For instance `0.25` for a 25% overlap.<br><br>&nbsp;&nbsp;&nbsp;&nbsp;Default = `0.1`.
clusterer|*class* sklearn-API compatible clustering model : <br><br>&nbsp;&nbsp;&nbsp;&nbsp;The clustering algorithm to use. Can use any sklearn-API compatible clustering model, like `sklearn.cluster.KMeans()`, `sklearn.cluster.DBSCAN()`, or `hdbscan.HDBSCAN()`.<br><br>&nbsp;&nbsp;&nbsp;&nbsp;Default = `sklearn.cluster.DBSCAN()`

Returns|Description
---|---
graph|*dict* :<br><br>&nbsp;&nbsp;&nbsp;&nbsp;A dictionary with the links, nodes, and meta-information.

#### Examples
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
### Visualizing Graph
#### Default usage
```Python
html = mapper.visualize(graph,
                        path_html="mapper_visualization_output.html",
                        title="My Data",
                        custom_tooltips=None,
                        projected_X=None,
                        projected_X_names=[],
                        inverse_X=None,
                        inverse_X_names=[],
                        color_function=None,
                        custom_meta=None,
                        save_file=True)
```

Parameter|Description
---|---
graph |*dict* :<br><br>&nbsp;&nbsp;&nbsp;&nbsp;A dictionary with nodes and links. The output from `mapper.map()`.<br><br>&nbsp;&nbsp;&nbsp;&nbsp;Required.
title|*str* :<br><br>&nbsp;&nbsp;&nbsp;&nbsp;Title of the HTML-document. <br><br>&nbsp;&nbsp;&nbsp;&nbsp;Default = `"My Data"`.
custom_tooltips|*None* or<br>*NumPy array* or<br>*list* : <br><br>&nbsp;&nbsp;&nbsp;&nbsp;1-D NumPy array or list with tooltips for each member in inverse X. Example `["item1", "<a href='#'>item2<a><br>", "item3"]`, `[1, 0, 1]`. Default = `None`.
projected_X|*None* or<br>*NumPy array* : <br><br>&nbsp;&nbsp;&nbsp;&nbsp;2-D NumPy array with the projection. This is used for local cluster statistics. Default = `None`.
projected_X_names|*list* or<br>*NumPy array* : <br><br>&nbsp;&nbsp;&nbsp;&nbsp;1-D NumPy array or list with the projection dimension/column names. Example `["PCA1", "PCA2", "sum"]`. Default = `[]` (create default dimension names).
inverse_X|*None* or<br>*NumPy array* : <br><br>&nbsp;&nbsp;&nbsp;&nbsp;2-D NumPy array with the inverse X. This is used for local cluster statistics. Default = `None`. 
inverse_X_names|*list* or<br>*NumPy array* : <br><br>&nbsp;&nbsp;&nbsp;&nbsp;1-D NumPy array or list with the original dimension/column names. Example `["age", "is_mobile", "spend"]`. Default = `[]` (create default dimension names).
color_function|*None* or<br>*NumPy array* or<br>*list* : <br><br>&nbsp;&nbsp;&nbsp;&nbsp;1-D NumPy array or list a color function. This is used to color the nodes in the network. Example: `[0., 0.5, 1.]`, `df.age`, `sklearn.linear_model.Ridge().predict(X_inverse)`. Default = `None`.
custom_meta|*None* or <br>*list of tuple*: <br><br>&nbsp;&nbsp;&nbsp;&nbsp;. A list of tuples in the form:  `[(header, value)]`, to provide more custom information on the graph. Example: `[("Description", "We did..."), ("Cluster", "HDBSCAN()")]`. Default = `None`

Returns|Description
---|---
html|*str* :<br>&nbsp;&nbsp;&nbsp;&nbsp;A HTML-formated string with the visualization.

#### Examples
```Python

# Basic creation of a `.html` file at `kepler-mapper-output.html`
html = mapper.visualize(graph, path_html="kepler-mapper-output.html")

# Jupyter Notebook support
from kmapper import jupyter
html = mapper.visualize(graph, path_html="kepler-mapper-output.html")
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
## Applications
One of the beauties of Mapper is that it can be used on wide variety of data and problems. Here we highlight a few cases.

### Anomaly Detection <img src="http://i.imgur.com/N4YdyHS.png" height="220" width="220" align="right">

KeplerMapper can be used for anomaly detection. Anomaly detection is useful for fighting fraud and finding errors. Projecting with `knn_distance_5` can surface outliers. There are also specialized outlier detection algorithms, like the Isolation Forest and GLOSH, that make good projections for anomaly detection.

- Notebooks: [TDA Wisconsin Breast Cancer](#)
- Demos: [TDA Wisconsin Breast Cancer](#)

### Point-Cloud Data <img src="http://i.imgur.com/N4YdyHS.png" height="220" width="220" align="right">

- Notebooks:
- Demos:
<br><br><br><br><br><br>

### NLP <img src="http://i.imgur.com/N4YdyHS.png" height="220" width="220" align="right">

- Notebooks: [Word Vector Gender Bias](#). [UMAP Word2Vec](#).
- Demos: [Word Vector Gender Bias](#)
<br><br><br><br><br><br>

## Theory
### Topology <img src='https://i.imgur.com/iqj3i90.png' align=right width=300>
Topology started with Leonhard Euler and the famous problem of the Seven Bridges of Königsberg: Can one construct a path that crosses each bridge exactly once and reaches all islands?

The fundamental assumption in topology is that connectivity is more important than distance. This lack of distinction is important to why topology is useful for analyzing data. Instead of getting wrapped up in myopic details of how far apart two points are, topology is concerned with qualitative questions, like: how many holes does the object have?, or: how many pieces is it constructed out of? Essentially, topology is a way to explore the shape of data without concern for things like which metric to use.

Fundamental shapes of data that can be studied with topology:
- linearities
- non-linearities
- clusters
- flares
- loops

Real-world data is often complex and contains multiple different fundamental shapes.

### Topological Data Analysis <img src='https://i.imgur.com/C9Mclgf.png' align=right width=300 height=230>
In applied mathematics, topological data analysis (TDA) is an approach to the analysis of datasets using techniques from topology. Extraction of information from datasets that are high-dimensional, incomplete and noisy is generally challenging. TDA provides a general framework to analyze such data in a manner that is insensitive to the particular metric chosen and provides dimensionality reduction and robustness to noise. Beyond this, it inherits functoriality, a fundamental concept of modern mathematics, from its topological nature, which allows it to adapt to new mathematical tools.

TDA offers:
- A **lossy compressed mathematical representation** of a data set. You can study the global structure of a dataset, down to the details of a single data point, without incurring a cognitive overload.
- **Resistance to noise** and missing data. TDA retains significant features of the data.
- **Invariance**. Only connectedness matters. The skew, size, or orientation of data does not fundamentally change that data.
- A **data exploration** tool. Get answers to questions you haven't even asked yet.
- A methodology to **study the shape of data** and manifolds. TDA has a solid theoretical foundation and inherits functoriality.

### Mapper
Mapper is way to construct a graph (or simplicial complex) from data in a way that reveals the some of the topological features of the space. Though not exact, mapper is able to estimate important connectivity aspects of the underlying space of the data so that it can be explored in a visual format. This is an unsupervised method of generating a visual representation of the data that can often reveal new insights of the data that other methods cannot.

Informally, the Mapper algorithm works by performing a local clustering guided by a projection function. The steps are as follows:
- **Project** a dataset (for instance: `mean of x for x in X`, or `t-SNE(2d).fit_transform(X)`). You can use any projection function from maths, statistics, econometrics, or machine learning.
- **Cover** this projection with overlapping intervals/hypercubes. In theory you can use any interval shape, but KeplerMapper currently supports n-dimensional hypercubes.
- **Cluster** the points inside an interval (either apply clustering on the projection and suffer projection loss, or cluster on the inverse image/original data). You can use any clustering algorithm (hierarchical, density-based, etc.) and distance metric (does not need to be a proper metric that satisfies triangle inequality).
- The **clusters become nodes in a graph**.
- Due to the overlap, a single point can appear in multiple nodes. When there is such a member intersection, **draw an edge** between these nodes.
- Now to aid visual exploration:
  - Size the graph nodes by a function of interest (for instance: `number of members inside cluster`)
  - **Color the graph nodes by a function of interest** (for instance: `average customer spend`)
  - Shape the graph nodes by a function of interest (for instance: `squares for avg_timestamp < 2015, circles for avg_timestamp >= 2015`)
  - Size the graph edges by a function of interest (for instance: `number of intersecting members between nodes`)
  - Color the graph edges by a function of interest (for instance: `average color of connected nodes`)
  - Shape the graph edges by a function of interest (for instance: `dotted line when intersecting members < 3 else solid line`)
  - **Provide descriptive statistics** on the nodes and the graph. (for instance: `Kolmogorov–Smirnov test between node variables and dataset variables`.

## Uses & Mentions
KeplerMapper is actively used by the algebraic topology community.

-  **Jeffrey Seely** maps the monkey motor cortex during reaching
   movements [Notes on Topological Data
   Analysis](https://jsseely.github.io/notes/TDA/) and [Live
   Demo](http://www.columbia.edu/~jss2219/tda/m1_na_tt.html)
-  **Svetlana Lockwood** presented Kepler-Mapper at an ACM Workshop
   [Open Source Software for
   TDA](http://www.sci.utah.edu/~beiwang/acmbcbworkshop2016/slides/SvetlanaLockwood.pdf)
-  **Abbas H Rizvi et al.** mention Kepler-Mapper in the Nature paper
   [Single-cell topological RNA-seq analysis reveals insights into
   cellular differentiation and
   development](http://www.nature.com/nbt/journal/v35/n6/full/nbt.3854.html)
-  **Jin-Ku Lee et al.** mention Kepler-Mapper in the Nature paper [Spatiotemporal genomic architecture informs precision oncology in glioblastoma](http://palgrave.nature.com/ng/journal/v49/n4/full/ng.3806.html)
-  **Natalino Busa** maps credit risk [Predicting Defaulting on Credit
   Cards](https://www.linkedin.com/pulse/predicting-defaulting-credit-cards-natalino-busa)
-  **Mark Coudriau et al.** maps the Darknet [Topological analysis and
   visualisation of network monitoring data: Darknet case
   study](https://hal.inria.fr/hal-01403950/document)
-  **Steve Oudot et al.** from École Polytechnique give a course on TDA
   using Kepler-Mapper: [INF556 — Topological Data
   Analysis](https://moodle.polytechnique.fr/enrol/index.php?id=5053)
-  **George Lake et al.** from Universität Zürich use it for teaching
   data science: [ESC403 Introduction to Data
   Science](https://s3itwiki.uzh.ch/display/esc403fs2016/ESC403+Introduction+to+Data+Science+-+Spring+2016)
-  **Mikael Vejdemo-Johansson** maps process control systems [TDA as a
   diagnostics tool for process control
   systems.](http://cv.mikael.johanssons.org/talks/2016-05-epfl.pdf)
-  **Lertwittayatrai et al.** mention KeplerMapper in the paper 
   [Extracting Insights from the Topology of the JavaScript Package](https://arxiv.org/abs/1710.00446)
-  **Jeffrey Ray et al.** review KeplerMapper in Advances in Intelligent
   Networking and Collaborative Systems: [A Survey of Topological Data
   Analysis (TDA) Methods Implemented in
   Python](https://www.springerprofessional.de/en/a-survey-of-topological-data-analysis-tda-methods-implemented-in/14221146)
-  **Wei Guo et al.** succesfully use KeplerMapper in prediction of
   manufacturing systems: [Identification of key features using
   topological data analysis for accurate prediction of manufacturing
   system
   outputs](https://www.researchgate.net/publication/314185934_Identification_of_Key_Features_Using_Topological_Data_Analysis_for_Accurate_Prediction_of_Manufacturing_System_Outputs)

## References
KeplerMapper would not have been possible without the following researchers and contributors.

- **Gurjeet Singh, Facundo Mémoli, and Gunnar Carlsson** Mapper Algorithm [Topological Methods for the Analysis of High Dimensional Data Sets and 3D Object Recognition](http://www.ayasdi.com/wp-content/uploads/2015/02/Topological_Methods_for_the_Analysis_of_High_Dimensional_Data_Sets_and_3D_Object_Recognition.pdf)
- **Anthony Bak** Topological Data Analysis. Stanford Seminar. [Topological Data Analysis: How Ayasdi used TDA to Solve Complex Problems](https://www.youtube.com/watch?v=x3Hl85OBuc0) SF Data Mining. [Shape and Meaning.](https://www.youtube.com/watch?v=4RNpuZydlKY) 
- **Allison Gilmore** Projection vs. Inverse Image & Examples. MLconf ATL. [Topological Learning with Ayasdi](https://www.youtube.com/watch?v=cJ8W0ASsnp0)
- **Gunnar Carlsson** The shape of data. Conference Talk. [The shape of data](https://www.youtube.com/watch?v=kctyag2Xi8o). [Topology and Data](http://www.ams.org/images/carlsson-notes.pdf).
- **Gurjeet Singh** Business Value, Problems, Algorithms, Computation and User Experience of TDA 
Data Driven NYC. [Making Data Work](https://www.youtube.com/watch?v=UZH5xJXJG2I).
- **Daniel Müllner and Aravindakshan Babu** Implementation details and sample data 
[Python Mapper](http://danifold.net/mapper/index.html)
- **R. Ghrist** Applied Topology 
[Elementary Applied Topology](https://www.math.upenn.edu/~ghrist/notes.html)
- **Community effort** "Qualitative data analysis" 
[Applied Topology.org](http://appliedtopology.org/)
- **J. C. Gower, and G. J. S. Ross** Single Linkage Clustering 
[Minimum Spanning Trees and Single Linkage Cluster Analysis](http://www.cs.ucsb.edu/~veronika/MAE/mstSingleLinkage_GowerRoss_1969.pdf)
- **Saul Nathaniel** Maths. [Math articles](https://sauln.github.io/category/math)
- **Pedregosa, F. and Varoquaux, G. and Gramfort, A. and Michel, V. and Thirion, B. and Grisel, O. and Blondel, M. and Prettenhofer, P. and Weiss, R. and Dubourg, V. and Vanderplas, J. and Passos, A. and Cournapeau, D. and Brucher, M. and Perrot, M. and Duchesnay, E.** API, Clustering, and Manifold Learning 
[Scikit-learn: Machine Learning in Python](http://scikit-learn.org/)
- **Stéfan van der Walt, S. Chris Colbert and Gaël Varoquaux**. Scientific Computing in Python 
[The NumPy Array: A Structure for Efficient Numerical Computation](https://hal.inria.fr/inria-00564007/document)
- **Guido van Rossum** Python 
[Python Tutorial, Technical Report CS-R9526](https://ir.cwi.nl/pub/5007/05007D.pdf)
- **Mike Bostock, Tim Dwyer, Thomas Jakobsen** Force-directed Graphing/Clustering 
[Force-directed Graphs](http://bl.ocks.org/mbostock/4062045)
- **eyaler** Zoom/Pan/Drag/Highlight 
[eyaler's Github](https://github.com/eyaler)
- **Cindy Zhang, Danny Cochran, Diana Suvorova, Curtis Mitchell** Graphing 
[Grapher](https://github.com/ayasdi/grapher)
- **Dale Reagan** Color scales 
[Creating A Custom Hot to Cold Temperature Color Gradient for use with RRDTool](http://web-tech.ga-usa.com/2012/05/creating-a-custom-hot-to-cold-temperature-color-gradient-for-use-with-rrdtool/)
- **Google** Design [Material Design](https://design.google.com/)
- **Ayasdi** Design [Ayasdi Core Demonstration](http://www.ayasdi.com/product/core/)

## Contributing
KeplerMapper is a labor of open source. All contributions are very welcome. Please open an issue if you have any problem, question, user feedback, or feature request. See `CONTRIBUTING.md` for more.

We use NumPy docstrings and try to adhere to PEP8. Decreasing test coverage only in extraordinary circumstances.

## License
KeplerMapper is licensed under MIT. Basically: do whatever, but keep in mind the Disclaimer.

## Cite
Journal:
```
Hendrik Jacob van Veen, and Nathaniel Saul. (2017, November 17).
MLWave/kepler-mapper: 186f (Version 1.0.1). Zenodo.
http://doi.org/10.5281/zenodo.1054444
```
Bibtex:
```Bibtex
    @MISC {,
        author       = "Hendrik Jacob van Veen, and Nathaniel Saul",
        title        = "KeplerMapper",
        howpublished = "http://doi.org/10.5281/zenodo.1054444",
        month        = "nov",
        year         = "2017"
    }
```