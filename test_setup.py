#!/usr/bin/env python3
"""
Test script to verify RAG Assistant setup
"""

import requests
import time
import sys
import os

def test_milvus_connection():
    """Test if Milvus is accessible"""
    try:
        import pymilvus
        from pymilvus import connections
        
        print("🔍 Testing Milvus connection...")
        connections.connect("default", host="localhost", port="19530")
        
        # Try to list collections
        from pymilvus import utility
        collections = utility.list_collections()
        print(f"✅ Milvus connection successful. Collections: {collections}")
        
        connections.disconnect("default")
        return True
        
    except Exception as e:
        print(f"❌ Milvus connection failed: {e}")
        return False

def test_backend_api():
    """Test if the FastAPI backend is running"""
    try:
        print("🔍 Testing backend API...")
        response = requests.get("http://localhost:8000/", timeout=5)
        
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Backend API is running: {data}")
            return True
        else:
            print(f"❌ Backend API returned status {response.status_code}")
            return False
            
    except requests.exceptions.ConnectionError:
        print("❌ Backend API is not running (connection refused)")
        return False
    except Exception as e:
        print(f"❌ Backend API test failed: {e}")
        return False

def test_huggingface_token():
    """Test if Hugging Face token is configured"""
    token = os.getenv("HF_TOKEN", "")
    
    if token and token != "your_hf_token_here":
        print("✅ Hugging Face token is configured")
        return True
    else:
        print("⚠️  Hugging Face token not configured (set HF_TOKEN environment variable)")
        return False

def test_docker_services():
    """Test if Docker services are running"""
    try:
        import subprocess
        
        print("🔍 Testing Docker services...")
        result = subprocess.run(
            ["docker", "ps", "--format", "table {{.Names}}\t{{.Status}}"],
            capture_output=True, text=True, timeout=10
        )
        
        if result.returncode == 0:
            output = result.stdout
            if "milvus-standalone" in output and "Up" in output:
                print("✅ Milvus Docker service is running")
                return True
            else:
                print("❌ Milvus Docker service is not running")
                return False
        else:
            print("❌ Docker command failed")
            return False
            
    except Exception as e:
        print(f"❌ Docker test failed: {e}")
        return False

def main():
    """Run all tests"""
    print("🚀 RAG Assistant Setup Test")
    print("=" * 40)
    
    tests = [
        ("Docker Services", test_docker_services),
        ("Milvus Connection", test_milvus_connection),
        ("Backend API", test_backend_api),
        ("Hugging Face Token", test_huggingface_token),
    ]
    
    results = []
    
    for test_name, test_func in tests:
        print(f"\n{test_name}:")
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ Test failed with exception: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 40)
    print("📊 Test Results Summary:")
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"  {test_name}: {status}")
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! Your RAG Assistant is ready to use.")
        return 0
    else:
        print("⚠️  Some tests failed. Please check the setup instructions.")
        return 1

if __name__ == "__main__":
    sys.exit(main()) 