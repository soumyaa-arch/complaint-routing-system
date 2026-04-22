# AI Complaint Auto-Routing System

## Problem Statement

This project implements an AI/ML-based complaint routing system that automatically assigns incoming complaints to the most suitable officer. In addition, the system predicts complaint priority, estimates resolution time, and retrieves similar past complaints.

A key requirement of this project is that all models and processing must run locally without relying on external APIs or cloud services.

## Objectives

The system is designed to achieve the following:

* Automatically route complaints to appropriate officers
* Classify complaint priority as High, Medium, or Low
* Predict estimated resolution time in days (ETA)
* Retrieve similar past complaints using semantic similarity


## System Overview

The system processes complaint text and passes it through a machine learning pipeline consisting of embedding generation and multiple predictive models.

Pipeline flow:

User Input (Text)
→ Text Preprocessing
→ Sentence Embedding Generation
→ Machine Learning Models
→ Output Generation

The output includes assigned officer, predicted priority, estimated resolution time, and similar complaints.


## Machine Learning Components

### 1. Embedding Model

* Model: Sentence Transformers (all-MiniLM-L6-v2)
* Purpose: Convert complaint text into numerical vector representations
* Reason: Enables semantic understanding of complaints beyond keyword matching


### 2. Priority Classification

* Model: Logistic Regression
* Type: Multi-class classification
* Output: High / Medium / Low
* Reason: Lightweight, fast, and interpretable model suitable for small datasets



### 3. ETA Prediction

* Model: Random Forest Regressor
* Type: Regression
* Output: Estimated number of days for resolution
* Reason: Handles non-linear relationships effectively and provides stable predictions

### 4. Similarity Search

* Tool: FAISS (Facebook AI Similarity Search)
* Method: Vector similarity (L2 distance)
* Purpose: Retrieve top-k similar complaints from historical data
* Reason: Efficient and scalable vector search for semantic matching


### 5. Officer Routing

* Approach: Rule-based filtering using department/category
* Enhancement: Selects the most experienced officer within the category
* Future scope: Can be upgraded using embedding similarity



## Dataset Design

Since no dataset was provided, a synthetic dataset was created with the following structure:

### Complaints Dataset

* complaint_id
* text
* language
* category
* location
* submission_channel
* timestamp



### Officers Dataset

* officer_id
* name
* department
* location
* experience_years
* skills



### Complaint History Dataset

* complaint_id
* text
* category
* assigned_officer
* priority
* eta_days
* resolution_time_days

This dataset supports all machine learning tasks including classification, regression, and similarity search.



## Project Structure

complaint-routing-system/

* data/

  * complaints.csv
  * officers.csv
  * complaint_history.csv

* models/

  * priority_model.pkl
  * eta_model.pkl
  * priority_encoder.pkl

* src/

  * preprocess.py
  * train.py
  * inference.py
  * similarity.py
  * evaluate.py

* app.py

* requirements.txt

* README.md


## Installation

Install required dependencies:

pip install -r requirements.txt



## Execution Steps

### 1. Train Models

python src/train.py

### 2. Run Evaluation

python -m src.evaluate



### 3. Run Application

python app.py



## Sample Input

Complaint: Water leakage in my street
Category: water

## Sample Output

Priority: High
ETA: 2 days
Assigned Officer: O001
Similar Complaints: List of related complaints



## Evaluation Metrics

The system is evaluated using the following metrics:

* Accuracy (for priority classification)
* F1 Score (for classification performance)
* Mean Absolute Error (for ETA prediction)

Replace the values below with your actual results:

* Accuracy: XX
* F1 Score: XX
* MAE: XX

## Design Decisions

* Sentence embeddings are used instead of traditional text features to capture semantic meaning
* Logistic Regression is chosen for its simplicity and efficiency in classification tasks
* Random Forest is used for regression due to its robustness and ability to model non-linear patterns
* FAISS is used for scalable and fast similarity search
* The system is designed modularly to support future extensions such as audio and video input



## Limitations

* Current system primarily supports text input
* Dataset is synthetic and limited in size
* Officer routing is rule-based rather than fully learned
* Multilingual processing is not fully implemented


## Future Enhancements

* Add speech-to-text processing for audio/video complaints
* Improve routing using embedding-based similarity
* Expand dataset for better generalization
* Deploy a web-based interface
* Integrate multilingual translation pipeline


## Conclusion

This project demonstrates a complete end-to-end AI/ML pipeline for complaint routing using local models. It integrates multiple machine learning tasks including classification, regression, and similarity search into a unified system. The modular design ensures scalability and ease of extension.

## Author

Soumya Sarmista
