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