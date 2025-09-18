# _MOC: Mamba-based Multi-Scale One-Class Time-Series Anomaly Detection_
This repository provides the implementation of the _MOC: Mamba-based Multi-Scale One-Class Time-Series Anomaly Detection_ method, called _MOC_ bellow. 

The implementation uses the Merlion libraries.

## Installation
This code is based on `Python 3.12` and `PyTorch 2.6`. Additionally, we should install `saleforce-merlion v2.0.0` and `ts_dataset` as Merlion suggested.

```
pip install salesforce-merlion==2.0.0
```
This repository already includes the merlion's data loading package `ts_datasets`.
Download the data and unzip it in `data/iops_competition`.
e.g. For AIOps, download `phase2.zip` and unzip the `data/iops_competition/phase2.zip` before running the program.

## Repository Structure

### `conf`
This directory contains experiment parameters for the MOC model on IOpsCompetition, SWaT, and WADI datasets.

### `models`
Source code of the MOC models.

## Usage
```
# MOC Method
python MOC.py --selected_dataset IOpsCompetition --device cuda --seed 1
```

## MOC's main training algorithm
```
 Input: 
 a set of subsequence samples {X<sub>i</sub>}<sub>i=1</sub><sup>B</sup>,  
 labels {y<sub>i</sub>}<sub>i=1</sub><sup>B</sup>  

 Parameter:  
 structure of LoFE, GCE, OC  
 hypersphere center C, hypersphere radius L, batch size B,
 change center epochs e, total training epochs E,  
 constants ν, ε, γ
 hyperparameter weights α, β  

 Output:  
 network MOC, hypersphere center C  

 1:  C ← 0  
 2:  L ← 0  
 3:  for epoch = 1, 2, …, E do  
 4:      if epoch < e then    
 5:          C ← mean( MOC(X₁) + … + MOC(X_B) )  
 6:      end if  
 7:      for each batch (Xᵢ, y) in training data do  
 8:          feat_local  ← LoFE(Xᵢ)  
 9:          feat_global ← GCE(Xᵢ)  
10:          qᵢ ← OC(Concat(feat_local, feat_global))  
11:          dist ← 1 - cosine_similarity(qᵢ, C)  
12:          loss_oc ← || qᵢ - C ||²  
13:          Sᵢ ← || qᵢ - C ||² + dist  
14:          loss_sigma ← mean( max{0, γ - sqrt(qᵢ + ε)} )  
15:          if soft-boundary objective then  
16:              diff ← Sᵢ - L  
17:              loss_oc ← L + (1/ν) * mean( max(0, diff) )  
18:          else  
19:              loss_oc ← mean(Sᵢ)  
20:          end if  
21:          𝓛 ← α * loss_oc + β * loss_sigma  
22:          if soft-boundary objective and epoch ≥ e then  
23:              L ← quantile(Sᵢ, 1 - ν)  
24:          end if  
25:          update network MOC to minimize 𝓛  
26:      end for  
27:  end for  
28:  return network MOC, hypersphere center C  
```