# Waste Classification (CNN-05)
Syed Faiz ul Hussanain, Reg. 15268, CSC-342

## Problem
Classify waste images as Organic or Recyclable to support recycling.

## Dataset
https://www.kaggle.com/datasets/techsash/waste-classification-data

## Model
Custom CNN with 4 convolution blocks. Baseline vs improved (augmentation, batch norm, dropout).

## Technologies
Python, TensorFlow/Keras, scikit-learn, Streamlit

## Install and run
pip install -r requirements.txt
streamlit run app.py

## Results (test set, baseline model)
Accuracy 0.9033, precision 0.9038, recall 0.9006, F1 0.9019

![Confusion matrix](results/confusion_matrix.png)

## Screenshots
![App](screenshots/application.png)

## Live app
ADD LINK
