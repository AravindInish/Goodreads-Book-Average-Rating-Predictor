# 📚 Goodreads Book Rating Predictor

<p align="center">

<img src="https://img.shields.io/badge/Deep%20Learning-TensorFlow-orange?style=for-the-badge&logo=tensorflow" alt="TensorFlow"/>
<img src="https://img.shields.io/badge/Python-3.x-blue?style=for-the-badge&logo=python" alt="Python"/>
<img src="https://img.shields.io/badge/Streamlit-App-red?style=for-the-badge&logo=streamlit" alt="Streamlit"/>
<img src="https://img.shields.io/badge/Model-Regression-purple?style=for-the-badge" alt="Regression"/>
<img src="https://img.shields.io/badge/Dataset-11K%2B%20Books-success?style=for-the-badge" alt="Dataset"/>

</p>

<p align="center">
  <b>🧠 A multi-input deep learning system for predicting Goodreads book average ratings.</b>
</p>

<p align="center">
  From raw book metadata → feature engineering → embeddings → neural network → predicted rating 🚀
</p>

---

## 🌟 Overview

**Goodreads Book Rating Predictor** is a deep learning regression project that learns relationships between book metadata and its **average Goodreads rating**.

Instead of treating every feature in the same way, the model uses a **multi-input neural architecture**:

* 📊 Numerical features
* 🌍 Language information
* 🏢 Publisher identity
* ✍️ Author identity

Categorical entities such as authors and publishers are represented using **learnable embedding layers**, while numerical features are standardized before entering the network.

The trained model is also integrated into a **Streamlit application**, allowing users to enter book details and obtain a predicted average rating.

---

# 🎯 Project Objective

> **Can a neural network learn to estimate a book's average Goodreads rating from its metadata?**

The system takes information such as:

```text
Book Metadata
     │
     ├── Number of Pages
     ├── Ratings Count
     ├── Text Reviews Count
     ├── Language
     ├── Publisher
     └── Author
              │
              ▼
       Deep Learning Model
              │
              ▼
     Predicted Average Rating
```

---

# ✨ Key Highlights

| 🚀 Component                | Implementation      |
| --------------------------- | ------------------- |
| 🧠 Model Type               | Deep Neural Network |
| 🎯 Task                     | Regression          |
| 📚 Dataset                  | Goodreads Books     |
| 📊 Records                  | 11,123 books        |
| 🔢 Original Features        | 12                  |
| 🌍 Language Encoding        | One-Hot Encoding    |
| 🏢 Publisher Representation | 50-D Embedding      |
| ✍️ Author Representation    | 50-D Embedding      |
| 🧮 Numerical Scaling        | StandardScaler      |
| 🏗️ Dense Layers            | 128 → 64 → 1        |
| 🛡️ Regularization          | Dropout 0.3         |
| ⚡ Optimizer                 | Adam                |
| 📉 Loss                     | Mean Squared Error  |
| 📏 Metric                   | Mean Absolute Error |
| 💾 Checkpoint               | `best_model.h5`     |
| 🖥️ Frontend                | Streamlit           |

The dataset contains 11,123 rows with fields including `bookID`, `title`, `authors`, `average_rating`, `isbn`, `isbn13`, `language_code`, `num_pages`, `ratings_count`, `text_reviews_count`, `publication_date`, and `publisher`.

---

# 🏛️ System Architecture

```mermaid
flowchart TD

    A[📚 Goodreads Books Dataset] --> B[🔍 Data Loading]

    B --> C[🧹 Data Cleaning]

    C --> D[📊 Exploratory Data Analysis]

    D --> E[⚙️ Feature Engineering]

    E --> F1[🔢 Numerical Features]
    E --> F2[🌍 Language]
    E --> F3[🏢 Publisher]
    E --> F4[✍️ Author]

    F1 --> G1[StandardScaler]
    F2 --> G2[One-Hot Encoding]
    F3 --> G3[Publisher Embedding]
    F4 --> G4[Author Embedding]

    G1 --> H[🔗 Feature Fusion]
    G2 --> H
    G3 --> H
    G4 --> H

    H --> I[🧠 Dense 128]
    I --> J[🛡️ Dropout 0.3]
    J --> K[🧠 Dense 64]
    K --> L[🛡️ Dropout 0.3]
    L --> M[🎯 Linear Output]

    M --> N[⭐ Predicted Average Rating]

    N --> O[🖥️ Streamlit Application]
```

---

# 🔄 End-to-End ML Pipeline

```mermaid
flowchart LR

    A[📥 Raw Dataset]
    --> B[🧹 Cleaning]

    B --> C[🔎 EDA]

    C --> D[🛠️ Feature Engineering]

    D --> E[🔐 Encoding]

    E --> F[📏 Scaling]

    F --> G[✂️ Train / Validation / Test]

    G --> H[🧠 Model Training]

    H --> I[💾 Best Model]

    I --> J[🧪 Evaluation]

    J --> K[🚀 Deployment]

    K --> L[🖥️ Streamlit Prediction]
```

---

# 📊 Dataset

The project downloads the **Goodreads Books** dataset using KaggleHub.

```python
path = kagglehub.dataset_download(
    "jealousleopard/goodreadsbooks"
)
```

The loaded dataset contains:

```text
11,123 rows
12 columns
```

The notebook also confirms that the dataset has **no missing values** across the original columns.

### 📚 Core Features

```text
bookID
title
authors
average_rating       ← 🎯 Target
isbn
isbn13
language_code
num_pages
ratings_count
text_reviews_count
publication_date
publisher
```

---

# 🔍 Exploratory Data Analysis

The notebook examines distributions including:

* ⭐ Average rating
* 📖 Number of pages
* 🌍 Language distribution
* 🏢 Publisher diversity
* ✍️ Author diversity
* 📅 Publication year

The dataset contains **6,638 unique authors** and **2,289 unique publishers**.

Publication dates are converted into a dedicated `publication_year` feature after parsing invalid dates.

---

# 🧹 Data Preprocessing

## 1️⃣ Column Cleaning

Whitespace is removed from column names:

```python
df.columns = df.columns.str.strip()
```

---

## 2️⃣ Date Processing

```python
df['publication_date'] = pd.to_datetime(
    df['publication_date'],
    errors='coerce'
)

df['publication_year'] = (
    df['publication_date'].dt.year
)
```

---

## 3️⃣ Categorical Encoding

Three categorical variables are converted into numerical representations:

```text
Language
    ↓
Label Encoding
    ↓
One-Hot Encoding
```

```text
Publisher
    ↓
Label Encoding
    ↓
Embedding Layer
```

```text
Author
    ↓
Label Encoding
    ↓
Embedding Layer
```

The notebook explicitly uses label encoding for language, publisher and author, with publisher and author intended for embedding layers.

---

# 📐 Numerical Feature Scaling

The numerical variables are standardized using `StandardScaler`.

```python
numerical_features = [
    'num_pages',
    'ratings_count',
    'text_reviews_count',
    'average_rating'
]
```

The target `average_rating` is subsequently removed from the prediction input.

---

# ✂️ Dataset Split

The dataset is divided into:

```mermaid
pie title Dataset Split
    "Training — 70%" : 70
    "Validation — 15%" : 15
    "Testing — 15%" : 15
```

Actual split sizes:

```text
Training     → 7,784 samples
Validation   → 1,668 samples
Testing      → 1,669 samples
```

---

# 🧠 Deep Learning Architecture

This is the core of the project.

The model uses **four input branches** that are merged before passing through the dense network.

```mermaid
flowchart TD

    A[🔢 Numerical Input<br/>3 Features]
    B[🌍 Language Input<br/>27 One-Hot Features]
    C[🏢 Publisher Input<br/>Categorical ID]
    D[✍️ Author Input<br/>Categorical ID]

    C --> E[🏢 Publisher Embedding<br/>50 Dimensions]
    D --> F[✍️ Author Embedding<br/>50 Dimensions]

    A --> G[🔗 Concatenate]
    B --> G
    E --> G
    F --> G

    G --> H[🧠 Dense Layer<br/>128 Neurons<br/>ReLU]

    H --> I[🛡️ Dropout<br/>0.3]

    I --> J[🧠 Dense Layer<br/>64 Neurons<br/>ReLU]

    J --> K[🛡️ Dropout<br/>0.3]

    K --> L[🎯 Dense Output<br/>1 Neuron<br/>Linear]

    L --> M[⭐ Predicted Rating]
```

---

# 🧩 Model Components

### 🔢 Numerical Branch

Input:

```text
num_pages
ratings_count
text_reviews_count
```

Shape:

```text
(None, 3)
```

---

### 🌍 Language Branch

Language is converted into a one-hot representation.

```text
Language ID
     ↓
One-Hot Encoding
     ↓
27-dimensional vector
```

Model input:

```text
(None, 27)
```

---

### 🏢 Publisher Embedding

The model learns a dense representation for publishers.

```text
Publisher ID
     ↓
Embedding
     ↓
50-dimensional vector
```

Embedding parameters:

```text
114,450
```

---

### ✍️ Author Embedding

Authors are also represented using learnable embeddings.

```text
Author ID
     ↓
Embedding
     ↓
50-dimensional vector
```

Embedding parameters:

```text
331,900
```

---

# 🔗 Feature Fusion

After preprocessing:

```text
3 Numerical Features
        +
27 Language Features
        +
50 Publisher Embedding
        +
50 Author Embedding
        │
        ▼
   130 Features
```

The concatenated representation has shape:

```text
(None, 130)
```

---

# 🏗️ Neural Network

```text
                 INPUT
                   │
                   ▼
        ┌─────────────────────┐
        │   130 Features      │
        └──────────┬──────────┘
                   │
                   ▼
        ┌─────────────────────┐
        │ Dense Layer         │
        │ 128 Neurons         │
        │ ReLU                │
        └──────────┬──────────┘
                   │
                   ▼
        ┌─────────────────────┐
        │ Dropout             │
        │ Rate = 0.3          │
        └──────────┬──────────┘
                   │
                   ▼
        ┌─────────────────────┐
        │ Dense Layer         │
        │ 64 Neurons          │
        │ ReLU                │
        └──────────┬──────────┘
                   │
                   ▼
        ┌─────────────────────┐
        │ Dropout             │
        │ Rate = 0.3          │
        └──────────┬──────────┘
                   │
                   ▼
        ┌─────────────────────┐
        │ Output Layer        │
        │ 1 Neuron            │
        │ Linear              │
        └──────────┬──────────┘
                   │
                   ▼
             ⭐ Rating
```

---

# 📦 Model Statistics

| Layer               | Output |  Parameters |
| ------------------- | -----: | ----------: |
| Publisher Embedding |     50 |     114,450 |
| Author Embedding    |     50 |     331,900 |
| Dense               |    128 |      16,768 |
| Dense               |     64 |       8,256 |
| Output              |      1 |          65 |
| **Total**           |      — | **471,439** |

The notebook reports **471,439 trainable parameters**, approximately **1.80 MB**.

---

# ⚙️ Training Configuration

```python
model.compile(
    optimizer='adam',
    loss='mse',
    metrics=['mae']
)
```

### Training setup

```text
Optimizer       → Adam
Loss            → Mean Squared Error
Metric          → Mean Absolute Error
Maximum Epochs  → 100
Batch Size      → 32
Early Stopping  → Patience = 10
Checkpoint      → Best validation loss
```

---

# 🛡️ Training Strategy

```mermaid
flowchart TD

    A[🚀 Start Training]
    --> B[📦 Batch Size = 32]

    B --> C[🧠 Forward Pass]

    C --> D[📉 Calculate MSE]

    D --> E[🔄 Backpropagation]

    E --> F[⚡ Adam Optimizer]

    F --> G{Validation Loss Improved?}

    G -->|Yes| H[💾 Save Best Model]
    G -->|No| I[⏳ Continue Monitoring]

    H --> J[🔁 Next Epoch]
    I --> J

    J --> K{Early Stopping?}

    K -->|No| C
    K -->|Yes| L[🏁 Restore Best Weights]

    L --> M[✅ Final Model]
```

---

# 📈 Training Behaviour

The recorded training process shows the model improving rapidly during the early epochs.

Example:

```text
Epoch 1
Training Loss  ≈ 0.997
Training MAE   ≈ 0.659
Validation Loss ≈ 0.823
Validation MAE  ≈ 0.599

Epoch 3
Training Loss  ≈ 0.551
Training MAE   ≈ 0.429
Validation Loss ≈ 0.758
Validation MAE  ≈ 0.558
```

By later epochs, training loss continued decreasing while validation loss stopped improving consistently, demonstrating why early stopping/checkpointing was included.

> ⚠️ **Note:** The notebook does not provide a final `model.evaluate()` result on the held-out test set, so a final test MAE/MSE should not be claimed from this implementation.

---

# 💾 Model & Preprocessor Persistence

The project saves not only the neural network but also the preprocessing objects required for inference.

```mermaid
flowchart LR

    A[🧠 Trained Model]
    --> B[best_model.h5]

    C[🏢 Publisher Encoder]
    --> D[le_publisher.joblib]

    E[✍️ Author Encoder]
    --> F[le_authors.joblib]

    G[🌍 Language Encoder]
    --> H[le_language.joblib]

    I[📏 StandardScaler]
    --> J[scaler.joblib]
```

Saved artifacts:

```text
best_model.h5
le_publisher.joblib
le_authors.joblib
le_language.joblib
scaler.joblib
```

---

# 🖥️ Streamlit Application

The notebook also creates a Streamlit interface called:

> **Goodreads Book Average Rating Predictor**

Users can enter:

```text
📖 Book Title
✍️ Authors
🏢 Publisher
🌍 Language
📄 Number of Pages
⭐ Ratings Count
💬 Text Reviews Count
```

The application then preprocesses the inputs and feeds them into the trained model.

---

# 🔮 Inference Pipeline

```mermaid
flowchart TD

    A[👤 User Input]
    --> B[📋 Book Details]

    B --> C1[📄 Numerical Features]
    B --> C2[🌍 Language]
    B --> C3[🏢 Publisher]
    B --> C4[✍️ Author]

    C1 --> D1[📏 StandardScaler]
    C2 --> D2[🔢 One-Hot Encoding]
    C3 --> D3[🏢 Label Encoder]
    C4 --> D4[✍️ Label Encoder]

    D1 --> E[🧠 Trained Neural Network]
    D2 --> E
    D3 --> E
    D4 --> E

    E --> F[📊 Regression Output]

    F --> G[⭐ Predicted Average Rating]
```

---

# 🧪 Example Prediction Flow

```text
Book Title
"The Hitchhiker's Guide to the Galaxy"

Author
"Douglas Adams"

Publisher
"Pan Books"

Language
"eng"

Pages
200

Ratings Count
1000

Text Reviews
100

             ↓

      🧠 Deep Learning Model

             ↓

      ⭐ Predicted Rating
```

The Streamlit interface uses these fields as model inputs.

---

# 🛠️ Tech Stack

<p align="center">

<img src="https://skillicons.dev/icons?i=python,tensorflow,pandas,numpy" />

</p>

### Core

* 🐍 Python
* 🧠 TensorFlow / Keras
* 🐼 Pandas
* 🔢 NumPy
* 📊 Scikit-learn
* 💾 Joblib
* 🖥️ Streamlit
* ☁️ Google Colab
* 📦 KaggleHub

---

# 📂 Recommended Repository Structure

```text
Goodreads-Book-Rating-Predictor/
│
├── 📓 Goodreads_book.ipynb
│
├── 🖥️ app.py
│
├── 🧠 best_model.h5
│
├── 📦 le_publisher.joblib
├── 📦 le_authors.joblib
├── 📦 le_language.joblib
├── 📦 scaler.joblib
│
├── 📊 data/
│   └── books.csv
│
├── 🖼️ assets/
│   ├── architecture.png
│   └── app-preview.png
│
├── 📄 requirements.txt
├── 📄 README.md
└── 📄 LICENSE
```

---

# 🚀 Getting Started

## 1️⃣ Clone the Repository

```bash
git clone https://github.com/<your-username>/Goodreads-Book-Rating-Predictor.git

cd Goodreads-Book-Rating-Predictor
```

---

## 2️⃣ Create a Virtual Environment

```bash
python -m venv venv
```

### Windows

```bash
venv\Scripts\activate
```

### Linux / macOS

```bash
source venv/bin/activate
```

---

## 3️⃣ Install Dependencies

```bash
pip install tensorflow
pip install pandas numpy scikit-learn joblib streamlit
```

Or:

```bash
pip install -r requirements.txt
```

---

# ▶️ Run the Streamlit Application

```bash
streamlit run app.py
```

Then open:

```text
http://localhost:8501
```

The notebook demonstrates the same Streamlit deployment workflow using port `8501`.

---

# 🧠 Why Embeddings?

One of the strongest architectural decisions in this project is the use of **embedding layers** for high-cardinality categorical variables.

Instead of:

```text
Publisher
   ↓
Huge One-Hot Vector
```

the model learns:

```text
Publisher ID
     ↓
Embedding Layer
     ↓
Dense 50-D Representation
```

The same approach is used for authors.

This allows the neural network to learn useful latent representations while keeping the final feature representation compact.

---

# 🎯 Problem Formulation

This project is formulated as a **regression problem**.

```text
Input Features
      │
      ▼
 ┌───────────────┐
 │ Neural Network│
 └───────┬───────┘
         │
         ▼
Continuous Value
         │
         ▼
Average Rating
```

The final layer therefore uses:

```python
Dense(1, activation='linear')
```

rather than a classification softmax layer.

---

# 📌 Project Workflow at a Glance

```mermaid
journey
    title Goodreads Rating Prediction Pipeline
    section Data
      Download Dataset: 5: Dataset
      Load CSV: 5: Data
      Inspect Dataset: 4: Data
    section Preprocessing
      Clean Columns: 5: Processing
      Encode Categories: 5: Processing
      Scale Numerical Data: 5: Processing
    section Modeling
      Build Embeddings: 5: AI
      Fuse Features: 5: AI
      Train Neural Network: 5: AI
    section Deployment
      Save Model: 5: MLOps
      Build Streamlit App: 5: Deployment
      Generate Prediction: 5: User
```

---

# 🔬 What This Project Demonstrates

This project brings together several important machine learning concepts:

### 🧠 Deep Learning

Building a functional multi-input neural network with TensorFlow/Keras.

### 🔢 Feature Engineering

Transforming raw book metadata into model-ready numerical representations.

### 🏷️ Categorical Encoding

Using label encoding and one-hot encoding.

### 🧬 Embeddings

Learning dense representations for authors and publishers.

### 📏 Feature Scaling

Standardizing numerical features.

### 🛡️ Regularization

Using dropout to reduce overfitting.

### 📉 Regression

Predicting a continuous book-rating value.

### 💾 Model Persistence

Saving both the neural network and preprocessing pipeline.

### 🖥️ Deployment

Connecting the trained model to an interactive Streamlit interface.

---

# 🚧 Current Limitations

A professional ML project should also document what it **doesn't** do.

### 1. 📚 Metadata-only prediction

The model does not use:

* Book descriptions
* Reviews
* Cover images
* Genre text
* User-level reading history

Therefore, it is not a full recommendation engine.

### 2. 🧪 Test evaluation

The notebook creates a test set but does not show a final `model.evaluate()` result on it.

### 3. 🏷️ Unknown categories

The Streamlit application handles unseen publishers/authors by falling back to a default encoded value and displaying a warning.

### 4. 💾 HDF5 format

The notebook saves the best model as:

```text
best_model.h5
```

TensorFlow reports that HDF5 is a legacy format and recommends the native Keras format for newer workflows.

---

# 🔮 Future Improvements

```mermaid
mindmap
  root((📚 Goodreads AI))
    🧠 Model
      Attention
      Batch Normalization
      Hyperparameter Tuning
      Ensemble Models
    📖 Content
      Book Description
      Reviews
      Genre
      Cover Images
    👤 Personalization
      User Profiles
      Reading History
      Collaborative Filtering
    🚀 Deployment
      FastAPI
      Docker
      Cloud Deployment
      Model Monitoring
    📊 Evaluation
      Test MAE
      Test MSE
      R²
      Error Analysis
```

Potential next steps:

* 🔥 Add book description embeddings
* 📝 Use NLP on reviews
* 🖼️ Add cover-image features
* 🎯 Perform systematic hyperparameter tuning
* 📊 Add proper test-set evaluation
* 🔍 Add error analysis
* 🧠 Experiment with transformer embeddings
* 🚀 Deploy through Docker/FastAPI
* 📈 Add model monitoring
* 🔄 Migrate model saving to `.keras`

---

# 🏆 Learning Outcomes

Through this project, you can understand how to build a complete deep learning workflow:

```text
          DATA
           │
           ▼
    PREPROCESSING
           │
           ▼
   FEATURE ENGINEERING
           │
           ▼
      EMBEDDINGS
           │
           ▼
   NEURAL NETWORK
           │
           ▼
       TRAINING
           │
           ▼
    MODEL STORAGE
           │
           ▼
      DEPLOYMENT
           │
           ▼
      PREDICTION
```

---

# 👨‍💻 Author

**Aravind**

> Building practical AI systems by turning datasets into deployable machine learning applications. 🚀

---

# ⭐ If You Like This Project

If this project helped you understand deep learning, embeddings, or ML deployment:

```text
⭐ Star the repository
🍴 Fork the project
🐛 Report issues
💡 Suggest improvements
🤝 Contribute
```

---

# 📜 License

This project is intended for educational and experimental purposes.

Add your preferred license before publishing the repository.

---

<p align="center">

### 📚 Predict. Learn. Build. Repeat. 🧠

**Goodreads Book Rating Predictor**

</p>
