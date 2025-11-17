# fake-news-detection
# 📰 Fake News Detection using Machine Learning (Flask + NLP)

This project detects whether a news article is **Real** or **Fake** using **Natural Language Processing (NLP)** and **Machine Learning**.  
It includes a trained ML model, text preprocessing pipeline, TF-IDF vectorizer, and a Flask web application for user interaction.

---

## 🚀 Features

- ✔️ Real vs Fake News Classification  
- ✔️ TF-IDF Vectorization  
- ✔️ NLP Preprocessing  
  - Stopword Removal  
  - Stemming  
  - Lemmatization  
- ✔️ Logistic Regression ML Model  
- ✔️ Flask Web App Interface  
- ✔️ Trained Model (`model.pkl`) + Vectorizer (`vectorizer.pkl`)  
- ✔️ Clean UI for entering news text  
- ✔️ Google Drive hosted dataset  

---

## 📂 Dataset (Download Link)

Since GitHub doesn't allow large files, the dataset is stored in Google Drive:

| File | Download Link |
|------|---------------|
| **True.csv** | https://drive.google.com/file/d/1PkRiwEmwgOQ_tH2fSb6Nwmz0hNJVpx4Y/view?usp=drive_link |
| **Fake.csv** | https://drive.google.com/file/d/1ZGwqUkX9B6-zYoPZrs_bvVyr8kqa0fLM/view?usp=sharing |

Download both files and place them inside your project folder **before training the model**.

---

## 🧠 Machine Learning Model

The model uses:

- **Logistic Regression**
- **TF-IDF Vectorization**
- **Balanced dataset**
- **Full preprocessing pipeline**

### 🏆 Model Performance

After training:

Accuracy: 98.46%

Confusion Matrix:
[[4587 82]
[ 56 4255]]

Precision, Recall, F1 Score = 0.98+


---

## 🛠 Technologies Used

- **Python**
- **Flask**
- **NLTK**
- **Scikit-learn**
- **Pandas**
- **HTML / CSS**
- **Pickle**

---

## 🧹 NLP Preprocessing Pipeline

Each news article goes through:

1. Lowercasing  
2. Removing non-alphabet characters  
3. Tokenization  
4. Stopword removal  
5. Lemmatization  
6. Stemming  
7. Joining cleaned tokens back  

This ensures maximum model accuracy.

---

## 📁 Project Structure

fake-news-detection/
│── static/
│ └── style.css
│── templates/
│ ├── index.html
│ └── result.html
│── model.pkl
│── vectorizer.pkl
│── train_model.py
│── app.py
│── .gitignore
│── README.md


---

## ▶️ How to Run the Project

### 1️⃣ Install Dependencies

pip install -r requirements.txt

pip install flask pandas scikit-learn nltk


---

### 2️⃣ Train the Model (only once)

Place **True.csv** and **Fake.csv** in the project folder, then run:

python train_model.py

This will generate:

- `model.pkl`
- `vectorizer.pkl`

---

### 3️⃣ Run the Flask App


python app.py
Open your browser and go to:
http://127.0.0.1:5000/


---

## 🖥 Web App Screenshots (Add your images later)

You can add images like this:

<img width="1721" height="667" alt="Screenshot 2025-11-17 194950" src="https://github.com/user-attachments/assets/3dc032a7-9c54-47ce-acf8-05e05792b572" />


---

## 📜 License

This project is open-source and free to use for learning and research.

---

## ✨ Author

**Riya Shaikh**  
GitHub: https://github.com/Riya123-shaikh  
LinkedIn: https://www.linkedin.com/in/riya-shaikh-a49771307  

---

## ⭐ If you like this project, don't forget to star the repo!

