#!/usr/bin/env python3
"""
Simple startup script for RAG Medical QA
"""
import uvicorn

if __name__ == "__main__":
    print("🚀 Starting Simple RAG Medical QA System...")
    print("📱 Open your browser to: http://127.0.0.1:8000")
    print("⏹️  Press Ctrl+C to stop")
    
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True) 