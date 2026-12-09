# Third-party code and data

| Component | Use here | License |
| --- | --- | --- |
| [scikit-learn](https://github.com/scikit-learn/scikit-learn) | `LabelPropagation`, `LabelSpreading`, `KNeighborsClassifier`, `NearestNeighbors`, `LogisticRegression`, `PCA`, `f1_score` (library calls) | BSD-3-Clause |
| [SciPy](https://github.com/scipy/scipy) | sparse k-NN graph for the GCN | BSD-3-Clause |
| Label Propagation (Zhu & Ghahramani 2002), Label Spreading (Zhou et al. 2004), GCN (Kipf & Welling 2017), Co-Training (Blum & Mitchell 1998), Tri-Training (Zhou & Li 2005), Seeded K-Means (Basu et al. 2002), semi-supervised EM for Gaussian mixtures | GCN, Co-Training, Tri-Training, Seeded K-Means and the EM re-implemented from the papers; LP / LS through scikit-learn | - |
| [solo-learn](https://github.com/vturrisi/solo-learn) | LARS and CIFAR recipe values in `code/ssl_train.py` (used here only to load the backbones and extract features) | MIT |
| [USB - Unified Semi-supervised Learning Benchmark](https://github.com/microsoft/Semi-supervised-learning) (Microsoft) | default hyper-parameters of the deep semi-supervised methods in `code/semisl_cls.py` (used here only for the labeled split) | MIT |
| [torchvision](https://github.com/pytorch/vision) | ResNet-18 definition | BSD-3-Clause |
| [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist), [EMNIST](https://www.nist.gov/itl/products-and-services/emnist-dataset) | glyphs of FashionLetters36 | MIT / NIST terms of use |

The backbones are the Working Group's own FashionLetters36 runs (Releases of the SSL repositories); no weights are
published here.
