## Installation

```
conda create -n rag python=3.12
conda activate rag
pip install -r requirements.txt
```

## Introduction

![](./images/1.png)

1.To evaluate the embedding model performance, run the following code:

```
python eval_embedding.py
```

2.To evaluate the fusion method performance, run the following code:

```
python eval_fusion_method.py
```

3.To eavaluate the end-to-end RAG performance, run the following code:

```
python tools/eval_RAG.py
```

4.To train the embedding model(DEM), run the following code:

```
torchrun --nproc-per-node 4 dist_train_amp.py
```

5.To finetune the embedding model, run the following code:

```
python finetune_bge.py
```

## Results:

![](./images/2.png)
