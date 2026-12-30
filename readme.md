Mini RAG Assistant

A small command-line assistant that answers questions from your own notes and PDFs. It is a learning project for Retrieval-Augmented Generation (RAG).

How it works
Reads .txt, .md and .pdf files from the notes folder and splits them into chunks.
Turns each chunk into an embedding with BAAI/bge-small-en-v1.5, on your computer.
Finds the chunks closest to your question.
Sends those chunks and the question to Gemini, which writes the answer.
Requirements
Python 3.10 or newer
A Gemini API key from https://aistudio.google.com/apikey
An internet connection
Setup (Windows PowerShell)

Run these in the project folder, one at a time:

powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
mkdir notes

On macOS or Linux:

bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
mkdir notes

Open .env and replace your_key_here with your key.

Use

Add your files to notes, then run:

python jarvis.py

Type a question, or exit to quit. The first run downloads the embedding model. Restart after changing your notes.

Settings (top of jarvis.py)
Setting	Meaning
MODELS	Gemini models, tried in order
TOP_K	Number of chunks sent to the model
DEBUG	True shows retrieved chunks, scores and model timing
Troubleshooting
Problem	Fix
Running scripts is disabled	Run the Set-ExecutionPolicy line above
ModuleNotFoundError	Activate .venv, then install the requirements again
API key error	Check the key in .env
429 or 503	Rate limit reached or model busy; wait and retry
No text found in a PDF	It may be scanned; OCR is not supported
Privacy

Retrieved chunks, their file names and your questions are sent to Google. On the free tier, do not use confidential or personal documents.

Limitations
No chat memory: each question is handled on its own
Embeddings are rebuilt at every start
Answers can be wrong; check important facts in the source