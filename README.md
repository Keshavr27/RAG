# RAG Code Assistant

A complete RAG (Retrieval-Augmented Generation) powered code assistant that combines FastAPI backend, Milvus vector database, and VS Code extension for intelligent code queries.

## 🏗️ Architecture

- **Backend**: FastAPI server with RAG pipeline
- **Vector Database**: Milvus for code embeddings
- **LLM**: GPT-OSS 20B via Hugging Face Inference API
- **Frontend**: VS Code extension with chat participant
- **Document Processing**: LangChain for text splitting and embedding

## 📋 Prerequisites

- Python 3.9+
- Node.js 18+
- Docker & Docker Compose
- VS Code 1.85.0+
- Hugging Face account with API token

## 🚀 Quick Start

### 1. Environment Setup

```bash
# Clone and navigate to project
cd rag-assistant

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install Python dependencies
pip install -r requirements.txt
```

### 2. Hugging Face Token Setup

**⚠️ IMPORTANT**: You need a Hugging Face token to use the GPT-OSS 20B model.

1. Go to [Hugging Face](https://huggingface.co/settings/tokens)
2. Create a new token with read permissions
3. Set the token as environment variable:

```bash
# On macOS/Linux
export HF_TOKEN="hf_your_token_here"

# On Windows
set HF_TOKEN=hf_your_token_here

# Or add to your shell profile (.bashrc, .zshrc, etc.)
echo 'export HF_TOKEN="hf_your_token_here"' >> ~/.bashrc
source ~/.bashrc
```

### 3. Start Milvus Vector Database

```bash
# Start Milvus services
docker-compose up -d

# Verify services are running
docker-compose ps
```

Expected output:
```
Name                Command               State           Ports         
--------------------------------------------------------------------------------
milvus-etcd         etcd -advertise- ...   Up      2379/tcp, 2380/tcp
milvus-minio        /usr/bin/docker- ...   Up      9000/tcp, 9001/tcp
milvus-standalone   /tini -- milvus ...   Up      0.0.0.0:19530->19530/tcp, 0.0.0.0:9091->9091/tcp
```

### 4. Ingest Code Documents

```bash
# Make sure you're in rag-assistant directory
cd rag-assistant

# Activate virtual environment
source venv/bin/activate

# Run ingestion script
python backend/ingest.py
```

This will:
- Connect to Milvus
- Create `codebase` collection
- Process files from `./repos` directory
- Generate embeddings and store in vector database

### 5. Start RAG Backend Server

```bash
# From rag-assistant directory
cd rag-assistant

# Activate virtual environment
source venv/bin/activate

# Start FastAPI server
uvicorn backend.server:app --reload --port 8000
```

Expected output:
```
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
INFO:     Started reloader process [XXXXX] using WatchFiles
INFO:     Started server process [XXXXX]
INFO:     Waiting for application startup.
✅ Connected to Milvus on startup
INFO:     Application startup complete.
```

### 6. Test RAG Backend

```bash
# Test health endpoint
curl http://localhost:8000/

# Test RAG query
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "How do I implement authentication in Spring Boot?"}'
```

### 7. Build VS Code Extension

```bash
# Navigate to frontend directory
cd frontend

# Install Node.js dependencies
npm install

# Compile TypeScript
npm run compile
```

### 8. Run Extension in Debug Mode

1. **Open VS Code** in the `rag-assistant` directory
2. **Press F5** or go to `Run and Debug` (Ctrl+Shift+D)
3. **Select "Extension"** from the debug configuration dropdown
4. **Click the green play button** or press F5

This will:
- Open a new VS Code window with your extension loaded
- Enable debugging and hot reloading
- Show console output in the debug console

### 9. Test Extension in Debug Mode

1. **Open Chat Interface**: `Ctrl+Shift+L` (or `Cmd+Shift+L` on Mac)
2. **Select "RAG Assistant"** from participant list
3. **Ask a question** about your codebase
4. **Check Debug Console** for logs and errors

## 🔧 Configuration

### Backend Configuration

- **Port**: Default 8000 (change in `uvicorn` command)
- **Milvus**: Default localhost:19530
- **HF Token**: Set via `HF_TOKEN` environment variable

### Extension Configuration

- **Backend URL**: Default `http://localhost:8000` (change in `extension.ts`)
- **Chat Participant ID**: `rag-assistant.chat-participant`

## 📁 Project Structure

```
rag-assistant/
├── backend/
│   ├── server.py          # FastAPI RAG server
│   ├── ingest.py          # Document ingestion script
│   └── requirements.txt   # Python dependencies
├── frontend/
│   ├── src/
│   │   └── extension.ts   # VS Code extension
│   ├── package.json       # Extension manifest
│   └── tsconfig.json      # TypeScript config
├── repos/                 # Code files to index
├── docker-compose.yml     # Milvus services
└── README.md             # This file
```

## 🐛 Troubleshooting

### Backend Issues

**"Failed to connect to Milvus"**
```bash
# Check if Milvus is running
docker-compose ps

# Restart Milvus
docker-compose down && docker-compose up -d
```

**"HF_TOKEN not configured"**
```bash
# Verify token is set
echo $HF_TOKEN

# Set token if missing
export HF_TOKEN="hf_your_token_here"
```

### Extension Issues

**"Extension not loading"**
- Check VS Code Developer Console (`Help` → `Toggle Developer Tools`)
- Verify compilation: `npm run compile`
- Check debug console for errors

**"Chat participant not appearing"**
- Restart VS Code after installation
- Verify extension is enabled in Extensions view
- Check `package.json` configuration

### Common Issues

**Port conflicts**
```bash
# Check what's using port 8000
lsof -i :8000

# Kill conflicting processes
kill -9 <PID>
```

**Memory issues during ingestion**
- Reduce chunk size in `ingest.py`
- Process fewer files at once
- Increase Docker memory limits

## 🧪 Testing

### Test RAG Pipeline

```bash
# Test with different question types
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "Show me examples of REST endpoints"}'

curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "How do I handle database connections?"}'
```

### Test Extension Commands

- **Ask RAG Assistant**: `Ctrl+Shift+P` → "Ask RAG Assistant"
- **Search Code**: `Ctrl+Shift+P` → "Search Code"
- **Chat Interface**: `Ctrl+Shift+L` → Select "RAG Assistant"

## 📚 API Reference

### POST /query

**Request:**
```json
{
  "question": "Your question here",
  "max_results": 5
}
```

**Response:**
```json
{
  "answer": "AI-generated answer",
  "sources": ["file1.py", "file2.js"]
}
```

### GET /status

**Response:**
```json
{
  "milvus_connected": true,
  "collection_loaded": true,
  "hf_token_configured": true
}
```

## 🚀 Production Deployment

### Backend
- Use production WSGI server (Gunicorn)
- Set proper CORS origins
- Use environment variables for configuration
- Add authentication/rate limiting

### Extension
- Package with `vsce package`
- Publish to VS Code Marketplace
- Add proper error handling and logging

### Milvus
- Use clustered deployment
- Configure persistent storage
- Set up monitoring and backups

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## 📄 License

This project is part of the RAG Assistant ecosystem.

## 🆘 Support

- Check the troubleshooting section above
- Review VS Code extension logs
- Check backend server logs
- Verify all services are running

---

**Happy coding with RAG! 🚀** 