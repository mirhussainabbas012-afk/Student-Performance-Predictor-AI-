# 🎓 Student Performance Predictor (AI)

> A Machine Learning engine built from scratch (No Scikit-Learn) to predict student exam scores based on study habits.

## 🧠 About The Project
This project implements **Linear Regression** using **Gradient Descent** manually. It takes raw student data (Study Hours, Sleep, Attendance), normalizes it to prevent mathematical instability, and trains a model to predict final grades with high accuracy.

**Key Concepts Applied:**
*   **Matrix Operations:** Vectorized calculations using `numpy.dot`.
*   **Gradient Descent:** Manual implementation of the backward pass.
*   **Data Normalization:** Scaling inputs (0-1) to ensure convergence.
*   **Inference Pipeline:** A production-ready prediction system for new data.

---

## 🛠️ Technologies
*   **Python 3.10+**
*   **Numpy:** For matrix multiplication and calculus.
*   **Pandas:** For data ingestion and cleaning.

---

## 🚀 How to Run

### 1. Clone & Setup
```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/student-predictor-ai.git

# Install dependencies
pip install numpy pandas
