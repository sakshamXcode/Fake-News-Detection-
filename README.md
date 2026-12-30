<img src=".github/banner.webp" alt="Fake news detector" width="100%">

# 📰 Fake News Detection App

## 🌟 Introduction
The **Fake News Detection App** is a machine learning-powered tool designed to identify and classify news articles as *fake* or *real*. By leveraging advanced Natural Language Processing (NLP) techniques, the app helps combat the spread of misinformation in today's digital age.

## 💡 Features
- Upload or input news articles for analysis.
- Provides a detailed classification of the article (*Fake* or *Real*).
- User-friendly interface for seamless interaction.
- High accuracy with an ML model trained on diverse datasets.

## How it works

The article becomes numbers, a decision tree reads them.

<a href=".github/flow.svg"><picture><source media="(max-width: 600px)" srcset=".github/flow-phone.svg"><img src=".github/flow.svg" width="100%" alt="How Fake news check works: Paste an article, then Strip the text, then Weigh the words, then Decision tree, then Reliable or not, then Labelled news, then Training"></picture></a>

<details><summary>The same steps in words, with the files that do them</summary>

1. **Paste an article.** Into the Streamlit page. <sub>you</sub> [`app.py`](app.py)
2. **Strip the text.** Small words out, endings cut off. <sub>server</sub> [`app.py`](app.py)
3. **Weigh the words.** Rare words count more (TF-IDF). <sub>server</sub> [`app.py`](app.py)
4. **Decision tree.** Scikit-learn, trained before. <sub>Model</sub> [`app.py`](app.py)
5. **Reliable or not.** The answer on the page. <sub>Answer</sub> [`app.py`](app.py)
6. **Labelled news.** Real and fake, 80% to learn from. <sub>data</sub> [`Model_Training.ipynb`](Model_Training.ipynb)
7. **Training.** A notebook saves words and tree. <sub>Notebook</sub> [`Model_Training.ipynb`](Model_Training.ipynb) → step 3

</details>

## 🚀 Technologies Used
- **Backend**: Python
- **Frontend**: Streamlit, Javascript
- **Machine Learning**: 
  - Numpy, Pandas
  - Scikit-learn
- **Dataset**: [Kaggle Fake News Dataset](https://www.kaggle.com/clmentbisaillon/fake-and-real-news-dataset) (or specify your source)

## ⚒️ Installation and Setup
1. Clone this repository:
   ```bash
   git clone https://github.com/sakshamXcode/Fake-News-Detection-.git
   ```
2. Navigate to the project directory:
   ```bash
   cd fake-news-detection
   ```
3. Install the required Python libraries:
   ```bash
   pip install -r requirements.txt
   ```
4. Start the Streamlit server:
   ```bash
   streamlit run app.py
   ```
5. Open your browser and navigate to:
   ```
   http://127.0.0.1:5000
   ```

## 📙 Usage
1. Enter the news article text or upload a file.
2. Click **Detect**.
3. View the result indicating whether the news is *Fake* or *Real*.

## 🧮 Contributions
Contributions are welcome! Feel free to:
- Report bugs
- Suggest features
- Submit pull requests

## 📜 License
This project is a learning project where I encorporated the works of ma ny different youtube teachers and produced the most optimal code, 
the project is not Licensed under my name.

## 📧 Contact
If you have any questions or suggestions, feel free to contact me:  
- **Name**: Saksham Singh  
- **Email**: [sakshamsingh4848@gmail.com](mailto:sakshamsingh4848@gmail.com)
