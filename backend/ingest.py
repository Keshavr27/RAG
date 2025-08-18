#!/usr/bin/env python3
"""
Document ingestion script for RAG Code Assistant
Loads code files from ./repos directory and stores them in Milvus
"""

import os
import glob
from pathlib import Path
from pymilvus import connections, Collection, FieldSchema, CollectionSchema, DataType, utility
from langchain.text_splitter import RecursiveCharacterTextSplitter
import hashlib

def connect_to_milvus():
    """Connect to Milvus database"""
    try:
        connections.connect("default", host="localhost", port="19530")
        print("✅ Connected to Milvus")
        return True
    except Exception as e:
        print(f"❌ Failed to connect to Milvus: {e}")
        return False

def create_collection():
    """Create the codebase collection if it doesn't exist"""
    collection_name = "codebase"
    
    # Check if collection already exists
    if utility.has_collection(collection_name):
        print(f"✅ Collection '{collection_name}' already exists")
        return Collection(collection_name)
    
    # Define collection schema
    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535),
        FieldSchema(name="file_path", dtype=DataType.VARCHAR, max_length=500),
        FieldSchema(name="file_type", dtype=DataType.VARCHAR, max_length=50),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=384)
    ]
    
    schema = CollectionSchema(fields=fields, description="Code snippets and documentation")
    
    # Create collection
    collection = Collection(name=collection_name, schema=schema)
    
    # Create index for vector search
    index_params = {
        "metric_type": "L2",
        "index_type": "IVF_FLAT",
        "params": {"nlist": 128}
    }
    collection.create_index(field_name="embedding", index_params=index_params)
    
    print(f"✅ Created collection '{collection_name}' with index")
    return collection

def load_documents():
    """Load documents from ./repos directory"""
    repos_dir = Path("./repos")
    if not repos_dir.exists():
        print("⚠️ ./repos directory not found, creating it with sample files")
        repos_dir.mkdir(exist_ok=True)
        
        # Create some sample code files for testing
        sample_files = {
            "sample.py": "def hello_world():\n    print('Hello, World!')\n\nclass Calculator:\n    def add(self, a, b):\n        return a + b",
            "sample.js": "function greet(name) {\n    return `Hello, ${name}!`;\n}\n\nconst utils = {\n    multiply: (a, b) => a * b\n};",
            "sample.md": "# Sample Documentation\n\nThis is a sample markdown file for testing the RAG pipeline.\n\n## Features\n- Code search\n- Documentation retrieval\n- AI-powered assistance"
        }
        
        for filename, content in sample_files.items():
            with open(repos_dir / filename, 'w') as f:
                f.write(content)
        print("✅ Created sample files in ./repos directory")
    
    # Find all code and text files
    extensions = ['*.py', '*.js', '*.ts', '*.java', '*.cpp', '*.c', '*.h', '*.hpp', '*.md', '*.txt', '*.rst']
    files = []
    
    for ext in extensions:
        files.extend(glob.glob(str(repos_dir / "**" / ext), recursive=True))
    
    print(f"📁 Found {len(files)} files to process")
    return files

def split_documents(files):
    """Split documents into chunks"""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,  # Increased chunk size for better context
        chunk_overlap=100,  # Increased overlap to preserve context
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )
    
    chunks = []
    for file_path in files:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Split content into chunks
            file_chunks = text_splitter.split_text(content)
            
            for i, chunk in enumerate(file_chunks):
                # Skip chunks that are too long (over 50KB to be safe)
                if len(chunk.encode('utf-8')) > 50000:
                    print(f"⚠️ Skipping chunk {i} from {file_path} - too long ({len(chunk.encode('utf-8'))} bytes)")
                    continue
                
                # Clean and validate the chunk
                cleaned_chunk = clean_chunk(chunk)
                if cleaned_chunk and len(cleaned_chunk.strip()) > 10:  # Only add non-empty chunks
                    chunks.append({
                        'text': cleaned_chunk,
                        'file_path': str(file_path),
                        'file_type': Path(file_path).suffix
                    })
                
        except Exception as e:
            print(f"⚠️ Error reading {file_path}: {e}")
    
    print(f"✂️ Split documents into {len(chunks)} chunks")
    
    # Filter out low-quality chunks and prioritize meaningful ones
    filtered_chunks = []
    for chunk in chunks:
        text = chunk['text']
        
        # Skip chunks that are mostly punctuation or incomplete
        if len(text.strip()) < 30:
            continue
            
        # Skip chunks that are just single characters or operators
        if text.strip() in ['}', '{', ';', ',', '.', '(', ')', '[', ']']:
            continue
            
        # Keep chunks that contain actual code or meaningful text
        if any(char.isalnum() for char in text) and len(text.split()) > 3:
            filtered_chunks.append(chunk)
    
    print(f"✅ Filtered to {len(filtered_chunks)} quality chunks")
    return filtered_chunks

def clean_chunk(chunk: str) -> str:
    """Clean and validate a text chunk"""
    if not chunk or len(chunk.strip()) < 10:
        return ""
    
    # Remove chunks that are just punctuation or whitespace
    if chunk.strip() in ['}', '{', ';', ',', '.', '(', ')', '[', ']']:
        return ""
    
    # Remove chunks that start or end with incomplete syntax
    lines = chunk.split('\n')
    if len(lines) > 1:
        # Check if first line is incomplete (starts with operator or punctuation)
        if lines[0].strip() and lines[0].strip()[0] in ['}', ';', ',', '.', ')', ']']:
            chunk = '\n'.join(lines[1:])
        
        # Check if last line is incomplete (ends with operator or punctuation)
        if lines[-1].strip() and lines[-1].strip()[-1] in ['{', '(', '[']:
            chunk = '\n'.join(lines[:-1])
    
    # Remove chunks that are too short after cleaning
    if len(chunk.strip()) < 20:
        return ""
    
    return chunk.strip()

def generate_embeddings(chunks):
    """Generate embeddings for text chunks"""
    print("🔄 Generating embeddings...")
    embeddings = []
    
    for chunk in chunks:
        # Simple hash-based embedding for demonstration
        # In production, use sentence-transformers or OpenAI embeddings
        text_hash = hash(chunk['text']) % 1000000
        embedding = [float((text_hash + i) % 100) / 100.0 for i in range(384)]
        embeddings.append(embedding)
    
    print(f"✅ Generated {len(embeddings)} embeddings")
    return embeddings

def insert_data(collection, chunks, embeddings):
    """Insert data into Milvus collection"""
    print("📥 Inserting data into Milvus in batches...")
    
    batch_size = 1000  # Insert in smaller batches
    total_inserted = 0
    
    for i in range(0, len(chunks), batch_size):
        batch_end = min(i + batch_size, len(chunks))
        batch_chunks = chunks[i:batch_end]
        batch_embeddings = embeddings[i:batch_end]
        
        # Prepare batch data
        batch_data = [
            [chunk['text'] for chunk in batch_chunks],
            [chunk['file_path'] for chunk in batch_chunks],
            [chunk['file_type'] for chunk in batch_chunks],
            batch_embeddings
        ]
        
        # Insert batch
        collection.insert(batch_data)
        total_inserted += len(batch_chunks)
        
        print(f"📥 Inserted batch {i//batch_size + 1}/{(len(chunks) + batch_size - 1)//batch_size} ({len(batch_chunks)} chunks)")
    
    # Flush all data
    collection.flush()
    
    print(f"✅ Inserted {total_inserted} chunks into collection")
    print(f"📊 Collection now contains {collection.num_entities} entities")

def main():
    """Main ingestion process"""
    print("🚀 Starting document ingestion...")
    
    # Connect to Milvus
    if not connect_to_milvus():
        return
    
    try:
        # Create collection
        collection = create_collection()
        
        # Load and process documents
        files = load_documents()
        chunks = split_documents(files)
        
        if not chunks:
            print("⚠️ No chunks to process")
            return
        
        # Generate embeddings
        embeddings = generate_embeddings(chunks)
        
        # Insert data
        insert_data(collection, chunks, embeddings)
        
        print("🎉 Document ingestion completed successfully!")
        print(f"📚 Collection '{collection.name}' is ready for queries")
        
    except Exception as e:
        print(f"❌ Error during ingestion: {e}")
    finally:
        # Disconnect from Milvus
        try:
            connections.disconnect("default")
            print("✅ Disconnected from Milvus")
        except:
            pass

if __name__ == "__main__":
    main() 