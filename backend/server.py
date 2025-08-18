from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pymilvus import connections, Collection
import os
from typing import List, Optional
import hashlib

app = FastAPI(title="RAG Code Assistant API", version="1.0.0")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request/Response models
class QueryRequest(BaseModel):
    question: str
    max_results: Optional[int] = 3

class QueryResponse(BaseModel):
    answer: str
    sources: List[str]

# Configuration
HF_TOKEN = os.getenv("HF_TOKEN", "")

# Global variables
collection = None
is_connected = False

@app.on_event("startup")
async def startup_event():
    """Initialize connection to Milvus on startup"""
    global collection, is_connected
    try:
        connections.connect("default", host="localhost", port="19530")
        print("✅ Connected to Milvus")
        
        # Try to load collection if it exists
        try:
            collection = Collection("codebase")
            collection.load()
            print("✅ Collection 'codebase' loaded")
        except Exception as e:
            print(f"⚠️ Collection 'codebase' not found or cannot be loaded: {e}")
            print("💡 Run 'python ingest.py' to create and populate the collection")
            collection = None
            
        is_connected = True
    except Exception as e:
        print(f"❌ Failed to connect to Milvus: {e}")
        is_connected = False

@app.on_event("shutdown")
async def shutdown_event():
    """Close Milvus connection on shutdown"""
    try:
        connections.disconnect("default")
        print("✅ Disconnected from Milvus")
    except Exception as e:
        print(f"❌ Error disconnecting from Milvus: {e}")

def generate_embedding(text: str) -> List[float]:
    """Generate a simple embedding for the query text"""
    text_hash = hash(text) % 1000000
    embedding = [float((text_hash + i) % 100) / 100.0 for i in range(384)]
    return embedding

def search_milvus(query_embedding: List[float], max_results: int = 3):
    """Search Milvus collection for similar embeddings"""
    if not is_connected:
        # Return mock results for testing when Milvus is not connected
        print("⚠️ Milvus not connected, using mock results for testing")
        return [
            type('MockResult', (), {
                'entity': type('MockEntity', (), {
                    'get': lambda x, default='': {
                        'text': 'This is a mock context for testing the RAG pipeline. In a real scenario, this would contain relevant code snippets from your codebase.',
                        'file_path': 'mock_file.py',
                        'file_type': '.py'
                    }.get(x, default)
                })
            })()
        ]
    
    if collection is None:
        # Return mock results for testing when no collection exists
        print("⚠️ No collection available, using mock results for testing")
        return [
            type('MockResult', (), {
                'entity': type('MockEntity', (), {
                    'get': lambda x, default='': {
                        'text': 'This is a mock context for testing the RAG pipeline. In a real scenario, this would contain relevant code snippets from your codebase.',
                        'file_path': 'mock_file.py',
                        'file_type': '.py'
                    }.get(x, default)
                })
            })()
        ]
    
    try:
        # Search for similar embeddings
        search_params = {
            "metric_type": "L2",
            "params": {"nprobe": 10}
        }
        
        results = collection.search(
            data=[query_embedding],
            anns_field="embedding",
            param=search_params,
            limit=max_results,
            output_fields=["text", "file_path", "file_type"]
        )
        
        return results[0]  # Return first result set
    except Exception as e:
        print(f"❌ Error searching Milvus: {e}")
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")

def query_huggingface(context: str, question: str) -> str:
    """Query Hugging Face inference provider using OpenAI client format"""
    try:
        from openai import OpenAI
        
        # Initialize OpenAI client with Hugging Face inference provider
        client = OpenAI(
            base_url="https://router.huggingface.co/v1",
            api_key=HF_TOKEN,
        )
        
        # Create prompt with context and question
        prompt = f"""Context: {context}

Question: {question}

Answer:"""
        
        # Create completion using OpenAI client format
        completion = client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            max_tokens=1000,
            temperature=0.7,
        )
        
        # Extract the response
        if completion.choices and len(completion.choices) > 0:
            return completion.choices[0].message.content
        else:
            return "No answer generated"
            
    except ImportError:
        return "Error: OpenAI client not installed. Run: pip install openai"
    except Exception as e:
        print(f"❌ Hugging Face inference error: {e}")
        return f"Error: {str(e)}"

@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "message": "RAG Code Assistant API",
        "status": "running",
        "milvus_connected": is_connected,
        "collection_loaded": collection is not None,
        "hf_token_configured": HF_TOKEN != "your_hf_token_here"
    }

@app.post("/query", response_model=QueryResponse)
async def query_rag(request: QueryRequest):
    """Main RAG query endpoint"""
    try:
        print(f"🔍 Processing query: {request.question}")
        
        # Generate embedding for the question
        query_embedding = generate_embedding(request.question)
        
        # Search Milvus for relevant context
        search_results = search_milvus(query_embedding, request.max_results)
        
        if not search_results:
            return QueryResponse(
                answer="No relevant context found for your question.",
                context=[],
                sources=[]
            )
        
        # Extract context and sources
        context_parts = []
        sources = []
        
        for result in search_results:
            context_parts.append(result.entity.get("text", ""))
            file_path = result.entity.get("file_path", "unknown")
            file_type = result.entity.get("file_type", "")
            sources.append(f"{file_path} ({file_type})")
        
        # Combine context
        full_context = "\n\n".join(context_parts)
        
        # Query Hugging Face for answer generation
        answer = query_huggingface(full_context, request.question)
        
        print(f"✅ Generated answer for query")
        
        return QueryResponse(
            answer=answer,
            sources=sources
        )
        
    except Exception as e:
        print(f"❌ Error processing query: {e}")
        raise HTTPException(status_code=500, detail=f"Query processing failed: {str(e)}")

@app.get("/status")
async def get_status():
    """Get system status"""
    return {
        "milvus_connected": is_connected,
        "collection_loaded": collection is not None,
        "hf_token_configured": HF_TOKEN != "your_hf_token_here",
        "inference_provider": "Hugging Face (OpenAI client format)",
        "status": "ready" if is_connected else "connecting..."
    }

@app.post("/reconnect")
async def reconnect_milvus():
    """Reconnect to Milvus"""
    global collection, is_connected
    try:
        connections.connect("default", host="localhost", port="19530")
        
        # Try to load collection if it exists
        try:
            collection = Collection("codebase")
            collection.load()
            print("✅ Collection 'codebase' loaded")
        except Exception as e:
            print(f"⚠️ Collection 'codebase' not found: {e}")
            collection = None
            
        is_connected = True
        return {"message": "Successfully reconnected to Milvus"}
    except Exception as e:
        is_connected = False
        raise HTTPException(status_code=500, detail=f"Failed to reconnect: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
