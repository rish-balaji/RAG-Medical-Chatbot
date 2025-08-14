# 🤖 Simple RAG Medical QA System

A simple, working medical question-answering system built with FastAPI and TF-IDF. This project demonstrates a basic RAG (Retrieval-Augmented Generation) system for medical information.

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- pip

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/rish-balaji/RAG-Medical-Chatbot.git
cd RAG-Medical-Chatbot
```

2. **Create virtual environment**
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Start the server**
```bash
python start.py
```

5. **Open in browser**
Go to: **http://127.0.0.1:8000**

## 🎯 Features

- ✅ **Simple Web Interface** - Clean, responsive chat interface
- ✅ **RAG Search** - TF-IDF document retrieval for relevant information
- ✅ **Medical Knowledge** - Semaglutide safety, guidelines, and patient information
- ✅ **Click-to-Test** - Example questions ready to use
- ✅ **Real-time Responses** - Instant AI-powered answers with citations
- ✅ **Source Attribution** - Clear references to medical documents

## 💬 Example Questions

Try these example questions:
- "What are the side effects of semaglutide?"
- "What are the clinical guidelines for semaglutide?"
- "How should patients take semaglutide?"

## 🛠️ How It Works

1. **Document Storage**: Medical documents stored in memory with structured content
2. **TF-IDF Search**: Uses scikit-learn's TF-IDF vectorizer to find relevant documents
3. **Response Generation**: Combines information from retrieved documents with proper formatting
4. **Web Interface**: Simple chat interface built with HTML, CSS, and JavaScript

## 📁 Project Structure

```
RAG-Medical-Chatbot/
├── app.py              # Main FastAPI application
├── start.py            # Startup script
├── requirements.txt    # Python dependencies
├── README.md          # This file
└── .gitignore         # Git ignore rules
```

## 🔧 Technical Details

- **Framework**: FastAPI
- **Search**: TF-IDF with scikit-learn
- **Frontend**: HTML/CSS/JavaScript
- **Dependencies**: FastAPI, Uvicorn, scikit-learn, numpy

## 🛑 Stop the Server

Press `Ctrl+C` in the terminal where the server is running.

## 🤝 Contributing

Feel free to submit issues and enhancement requests!

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

## ⚠️ Disclaimer

This is a demo system for educational purposes. Always consult healthcare professionals for medical advice. 