# 🧠 Forensic Face Recognition

An advanced forensic face recognition system built using **custom facial geometry features** and **multi-layered AI models** (Deep, LDA, Initial).  
This project aims to assist forensic analysts in identifying faces even after surgical or physical modifications by leveraging *stable anthropometric patterns*.

---

## 🚀 Features

- 🔍 **Face matching using multiple model layers** (Deep, LDA, Initial)
- 🧬 **Integration of 60+ custom facial features** (angles, distances, ratios)
- 📊 **Embedded dataset visualization** using PCA/LDA plots
- 🖼️ **Watermarked dashboard background** for forensic authenticity
- ⚡ **Local `.pkl` and `.csv` loading** for instant performance
- 🧩 **Modular structure** for easy debugging and future upgrades

---

## 📁 Folder Structure

```plaintext
Forensic_Face_Recognition/
│
├── app.py                     # Main Streamlit or Flask app
├── config.py                  # Configuration constants (paths, parameters)
├── requirements.txt           # All dependencies
├── README.md                  # This documentation file
│
├── models/                    # Pre-trained models & data files
│   ├── dataset_embeddings.pkl
│   ├── lda_model.pkl
│   ├── df_names_deep.pkl
│   ├── df_names_lda.pkl
│   ├── df_names_initial.pkl
│   └── scaler.pkl
│
├── data/                      # Processed and raw data
│   ├── facial_features_final.csv   # Final dataset used for model training
│   └── Main_Dataset_raw.zip        # (Optional) Raw data for reference
│
└── assets/
    └── emblem.png             # Faint watermark across dashboard background



```
---

## ⚙️ Setup & Installation

### 1. Create Virtual Environment
In PyCharm, create a new project with:
- **Interpreter Type:** Project venv  
- **Base Python:** Python 3.12 or higher  

Or manually:
```bash
python -m venv venv
venv\Scripts\activate      # On Windows
# source venv/bin/activate  # On Mac/Linux


