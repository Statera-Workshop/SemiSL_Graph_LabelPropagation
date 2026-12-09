# SemiSL_Graph_LabelPropagation

**Label Propagation and Label Spreading on frozen SSL features of Crop36 (FashionLetters36) - PAI-SG SemiSL**

Part of the *Physical AI* reference series of the **Statera Working Group**. Graph-based methods of the semi-supervised Wave 3
comparison in [SSL_Wave3_FL36](https://github.com/Statera-Workshop/SSL_Wave3_FL36); deep semi-supervised methods of Wave 2 in [SemiSL_Wave2_FL36](https://github.com/Statera-Workshop/SemiSL_Wave2_FL36).

## Method

Symmetric k-NN graph (k 10) over the train and test crops. **Label Propagation** (Zhu & Ghahramani 2002) iterates
the row-normalised affinities with the labeled nodes clamped to their labels (scikit-learn, kernel knn, max 1,000
iterations); **Label Spreading** (Zhou et al. 2004) uses the symmetric normalisation and keeps a share alpha 0.2 of
the initial labels instead of clamping. Both deterministic.

**Common setup** (identical for the five graph / classical repositories; all methods side by side:
[SSL_Wave3_FL36](https://github.com/Statera-Workshop/SSL_Wave3_FL36)). Frozen 512-d ResNet-18 features of Crop36 (FashionLetters36 object crops, 36 classes; 26,716 train /
6,699 test) from five backbones: random init (seed 777), SimCLR / VICReg / Barlow Twins after 200 SSL epochs
([SSL_Contrastive_SimCLR](https://github.com/Statera-Workshop/SSL_Contrastive_SimCLR), [SSL_Redundancy_VICReg](https://github.com/Statera-Workshop/SSL_Redundancy_VICReg),
[SSL_Redundancy_BarlowTwins](https://github.com/Statera-Workshop/SSL_Redundancy_BarlowTwins)) and the supervised reference trained on all Crop36
labels (an upper reference, not a semi-supervised setting). BN statistics re-estimated on the train crops (labels
unused), features L2-normalised. Labeled = the crops of the labeled images of the nested image splits of
[SemiSL_Wave2_FL36](https://github.com/Statera-Workshop/SemiSL_Wave2_FL36) (1 % = 258 crops, 5 % = 1,340, 10 % = 2,653; lists in `splits/`).
The test crops are unlabeled nodes of the graph / EM (transductive); their labels are read only for the score.
Baseline: labeled-only kNN (k 10, cosine). Deterministic methods are run once; GCN, Co-Training and Tri-Training
with seeds 777 / 778 / 779 (mean, range in brackets). CPU, about one minute per run.

## Results (Crop36 test top-1)

**Label Propagation**

| Features | 1 % | 5 % | 10 % | kNN baseline 1 / 5 / 10 % |
| --- | --- | --- | --- | --- |
| random init (seed 777) | 0.104 | 0.345 | 0.453 | 0.209 / 0.388 / 0.454 |
| SimCLR 200 | 0.733 | 0.806 | 0.838 | 0.570 / 0.765 / 0.810 |
| VICReg 200 | 0.760 | 0.848 | 0.868 | 0.605 / 0.807 / 0.850 |
| Barlow Twins 200 | 0.787 | 0.842 | 0.865 | 0.598 / 0.797 / 0.832 |
| supervised, all Crop36 labels (upper reference) | 0.904 | 0.926 | 0.931 | 0.851 / 0.929 / 0.930 |

**Label Spreading**

| Features | 1 % | 5 % | 10 % | kNN baseline 1 / 5 / 10 % |
| --- | --- | --- | --- | --- |
| random init (seed 777) | 0.311 | 0.423 | 0.481 | 0.209 / 0.388 / 0.454 |
| SimCLR 200 | 0.708 | 0.799 | 0.826 | 0.570 / 0.765 / 0.810 |
| VICReg 200 | 0.744 | 0.829 | 0.855 | 0.605 / 0.807 / 0.850 |
| Barlow Twins 200 | 0.745 | 0.830 | 0.854 | 0.598 / 0.797 / 0.832 |
| supervised, all Crop36 labels (upper reference) | 0.905 | 0.923 | 0.927 | 0.851 / 0.929 / 0.930 |

With SSL features both beat labeled-only kNN most at 1 % labels: Label Propagation 0.787 on Barlow Twins features
(kNN 0.598) and 0.760 on VICReg (kNN 0.605); the gain shrinks to +0.02-0.04 at 10 %. On random features Label
Propagation breaks down at 1 % (0.104, below kNN 0.209) while Label Spreading keeps 0.311: hard clamping spreads the
few labels along a graph that does not follow the classes. On the supervised features both reach 0.90-0.93 (kNN 0.851
at 1 %).

## Run

```bash
python code/make_label_splits.py                 # nested labeled splits (needs FL36 at ~/SSL_Wave1/datasets)
python code/graph_semisl.py extract              # features of the 5 backbones (GPU, ~1 min each) -> ~/SSL_Wave3/feats
python code/graph_semisl.py run --backbone vicreg200 --ratio p10 --seed 777 --methods knn,lp,ls
python code/graph_semisl.py sweep                # 5 backbones + the Barlow / VICReg pair x 1 / 5 / 10 % x 3 seeds
```

Crop36 is built by `prep_ssl_data.py` of [SSL_Wave1_FL36](https://github.com/Statera-Workshop/SSL_Wave1_FL36); the
200-epoch backbones are in the Releases of the SSL repositories (paths: `BACKBONES` in `code/graph_semisl.py`).
`code/graph_semisl.py` holds all seven methods; `results/graph/g_sweep/` has every run (one JSON per backbone and
label ratio), `results/graph/features_knn.json` the full-label kNN of each feature set as a check against
[SSL_Wave1_FL36](https://github.com/Statera-Workshop/SSL_Wave1_FL36).
Third-party code: [THIRD_PARTY.md](THIRD_PARTY.md) (MIT notices of the imported helper code in `licenses/`).
