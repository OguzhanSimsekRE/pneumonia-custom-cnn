---
title: Pneumonia Classification
sdk: gradio
sdk_version: 6.31.0
app_file: app.py
pinned: false
---

# Pneumonia Classification Using a Customized CNN

Binary classification of grayscale chest X-rays: Normal and Pneumonia.

Dataset: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

Selected images: 400; train: 280, validation: 60, test: 60.

Known patient groups are separated; selected images with unknown patient IDs: 0.

The model uses three convolutional blocks with batch normalization, ReLU, max pooling, flattening, dropout and a sigmoid output. Training uses Adam and binary cross-entropy.

See the results folder for the classification metrics, confusion matrix, training history and efficiency measurements. The notebook reproduces training and evaluation.

Academic and research use only. This model is not clinically validated and must not be used for medical diagnosis or treatment. Do not upload identifiable patient information.

## Test results

| Metric | Value |
| --- | ---: |
| Accuracy | 50% |
| Precision | 50% |
| Recall / sensitivity | 100% |
| Specificity | 0% |
| F1-score | 0.667 |

At the 0.5 threshold, the model predicted pneumonia for all 60 test images. The results show poor discrimination between the two classes and do not support clinical use.

## Deployment

The Hugging Face Spaces deployment was attempted but did not complete because of authentication errors. See [deployment_log.txt](deployment_log.txt). No working public deployment URL has been verified.

## Run locally

Install the dependencies with `pip install -r requirements.txt` and run `python app.py` to launch the Gradio interface.

The repository contains an inference-only version of the trained model, with the optimizer state removed to fit GitHub's browser upload limit. The original model size recorded in the efficiency measurements refers to the training checkpoint. The weights and architecture are unchanged.

## Google Colab Link

https://colab.research.google.com/drive/1jmKG6BfmfHCdRERjJ2QyUSaIffqQEoS5#scrollTo=68da1c42

## Hugging Face Link
https://huggingface.co/spaces/blackrewitheyes/pneumonia-custom-cnn
