from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os

app = FastAPI(title="Simple RAG Medical QA")

# Sample medical documents
MEDICAL_DOCS = [
    {
        "id": "doc1",
        "title": "Semaglutide Safety Information",
        "content": "Semaglutide (Ozempic) is a GLP-1 receptor agonist. Common side effects include nausea, vomiting, diarrhea, abdominal pain, and constipation. These reactions are gastrointestinal in nature and are dose-related. Serious adverse reactions include pancreatitis and gallbladder disease. Patients should seek medical attention for severe, persistent abdominal pain."
    },
    {
        "id": "doc2", 
        "title": "Clinical Guidelines for Semaglutide",
        "content": "Semaglutide is indicated for glycemic control in adults with type 2 diabetes. Start with 0.25 mg once weekly for 4 weeks, then increase to 0.5 mg once weekly. Monitor gastrointestinal tolerance during dose escalation. Assess risk factors for pancreatitis before initiation. Consider weight loss effects in treatment planning."
    },
    {
        "id": "doc3",
        "title": "Patient Information - Semaglutide",
        "content": "Semaglutide is a medication that helps control blood sugar and can help with weight loss. Common side effects include nausea, vomiting, diarrhea, and stomach pain. These usually improve as your body gets used to the medication. If you have severe stomach pain that doesn't go away, call your doctor immediately."
    }
]

# Initialize TF-IDF
vectorizer = TfidfVectorizer(ngram_range=(1,2), stop_words="english")
doc_texts = [doc["content"] for doc in MEDICAL_DOCS]
doc_matrix = vectorizer.fit_transform(doc_texts)

class QuestionRequest(BaseModel):
    question: str

def search_documents(query: str, top_k: int = 2):
    """Search documents using TF-IDF"""
    query_vec = vectorizer.transform([query])
    similarities = cosine_similarity(query_vec, doc_matrix).flatten()
    top_indices = np.argsort(-similarities)[:top_k]
    return [MEDICAL_DOCS[i] for i in top_indices]

def generate_response(question: str, docs: list):
    """Generate a simple response based on retrieved documents"""
    if not docs:
        return "I don't have enough information to answer that question."
    
    # Simple response generation
    response_parts = []
    response_parts.append(f"**Answer to: {question}**\n")
    
    for i, doc in enumerate(docs, 1):
        response_parts.append(f"**Source {i}: {doc['title']}**")
        response_parts.append(doc['content'])
        response_parts.append("")
    
    response_parts.append("**Note:** This is a demo response. Always consult healthcare professionals for medical advice.")
    
    return "\n".join(response_parts)

@app.get("/", response_class=HTMLResponse)
async def home():
    """Simple web interface"""
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Simple RAG Medical QA</title>
        <style>
            body { font-family: Arial, sans-serif; max-width: 800px; margin: 0 auto; padding: 20px; }
            .chat-container { height: 400px; overflow-y: auto; border: 1px solid #ccc; padding: 10px; margin: 20px 0; }
            .input-group { display: flex; gap: 10px; }
            input[type="text"] { flex: 1; padding: 10px; }
            button { padding: 10px 20px; background: #007bff; color: white; border: none; cursor: pointer; }
            .example { margin: 10px 0; padding: 10px; background: #f8f9fa; cursor: pointer; }
        </style>
    </head>
    <body>
        <h1>🤖 Simple RAG Medical QA System</h1>
        <p>Ask questions about semaglutide and get AI-powered responses!</p>
        
        <div class="chat-container" id="chat">
            <div><strong>System:</strong> Hello! Ask me about semaglutide safety, guidelines, or patient information.</div>
        </div>
        
        <div class="input-group">
            <input type="text" id="question" placeholder="Ask a question..." />
            <button onclick="askQuestion()">Ask</button>
        </div>
        
        <h3>Example Questions:</h3>
        <div class="example" onclick="setQuestion('What are the side effects of semaglutide?')">
            What are the side effects of semaglutide?
        </div>
        <div class="example" onclick="setQuestion('What are the clinical guidelines for semaglutide?')">
            What are the clinical guidelines for semaglutide?
        </div>
        <div class="example" onclick="setQuestion('How should patients take semaglutide?')">
            How should patients take semaglutide?
        </div>
        
        <script>
            function setQuestion(q) {
                document.getElementById('question').value = q;
            }
            
            async function askQuestion() {
                const question = document.getElementById('question').value;
                if (!question) return;
                
                // Add user question
                const chat = document.getElementById('chat');
                chat.innerHTML += '<div><strong>You:</strong> ' + question + '</div>';
                
                // Show loading
                chat.innerHTML += '<div><em>AI is thinking...</em></div>';
                chat.scrollTop = chat.scrollHeight;
                
                try {
                    const response = await fetch('/ask', {
                        method: 'POST',
                        headers: {'Content-Type': 'application/json'},
                        body: JSON.stringify({question: question})
                    });
                    
                    const data = await response.json();
                    
                    // Remove loading and add response
                    chat.innerHTML = chat.innerHTML.replace('<div><em>AI is thinking...</em></div>', '');
                    chat.innerHTML += '<div><strong>AI:</strong> ' + data.answer.replace(/\\n/g, '<br>') + '</div>';
                    chat.scrollTop = chat.scrollHeight;
                    
                } catch (error) {
                    chat.innerHTML = chat.innerHTML.replace('<div><em>AI is thinking...</em></div>', '');
                    chat.innerHTML += '<div><strong>Error:</strong> Could not get response</div>';
                }
            }
            
            // Allow Enter key
            document.getElementById('question').addEventListener('keypress', function(e) {
                if (e.key === 'Enter') askQuestion();
            });
        </script>
    </body>
    </html>
    """

@app.post("/ask")
async def ask_question(request: QuestionRequest):
    """API endpoint for asking questions"""
    question = request.question.strip()
    
    # Search for relevant documents
    relevant_docs = search_documents(question)
    
    # Generate response
    answer = generate_response(question, relevant_docs)
    
    return {
        "question": question,
        "answer": answer,
        "sources": [doc["title"] for doc in relevant_docs]
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000) 