"""
Example 7: RAG System with Your Own JSON Files
===============================================
Load YOUR pharmacy claims JSON files and query them with AI!

This version lets you:
- Load your own JSON files
- Query them with natural language
- Get answers from YOUR specific data

Usage:
    python 7_rag_custom_json.py your_claims.json
    
Or use the sample data:
    python 7_rag_custom_json.py

NOTE: Install required packages:
      pip install chromadb sentence-transformers torch
"""

try:
    import chromadb
    import json
    from pathlib import Path
    import sys
    CHROMADB_AVAILABLE = True
except ImportError:
    CHROMADB_AVAILABLE = False


class CustomJSONRAG:
    """RAG system that works with any JSON structure"""
    
    def __init__(self):
        """Initialize the RAG system"""
        self.client = chromadb.Client()
        self.collection = self.client.create_collection(
            name="custom_documents",
            metadata={"description": "Custom JSON documents"}
        )
        print("✓ RAG system initialized")
    
    def load_json_file(self, file_path):
        """Load JSON file (single object or array)"""
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Handle both single object and array
        if isinstance(data, list):
            return data
        else:
            return [data]
    
    def add_documents(self, documents):
        """Add JSON documents to the database"""
        doc_texts = []
        metadatas = []
        ids = []
        
        for i, doc in enumerate(documents):
            # Convert JSON to searchable text
            doc_text = self._json_to_text(doc)
            doc_texts.append(doc_text)
            metadatas.append(doc)
            
            # Create ID from document or use index
            doc_id = doc.get('claim_id') or doc.get('id') or f"doc_{i}"
            ids.append(str(doc_id))
        
        # Add to vector database
        self.collection.add(
            documents=doc_texts,
            metadatas=metadatas,
            ids=ids
        )
        
        return len(documents)
    
    def _json_to_text(self, obj, prefix=""):
        """Convert JSON object to searchable text recursively"""
        if isinstance(obj, dict):
            text_parts = []
            for key, value in obj.items():
                # Make key human-readable
                readable_key = key.replace('_', ' ').title()
                
                if isinstance(value, (dict, list)):
                    nested = self._json_to_text(value, f"{readable_key}: ")
                    text_parts.append(nested)
                else:
                    text_parts.append(f"{readable_key}: {value}")
            return "\n".join(text_parts)
        
        elif isinstance(obj, list):
            return ", ".join(str(item) for item in obj)
        
        else:
            return str(obj)
    
    def query(self, question, n_results=3):
        """Query the database"""
        results = self.collection.query(
            query_texts=[question],
            n_results=n_results
        )
        
        return results
    
    def format_answer(self, question, results):
        """Format the answer from search results"""
        if not results['documents'][0]:
            return "No relevant documents found.", []
        
        answer_parts = [f"Found {len(results['metadatas'][0])} relevant document(s):\n"]
        
        for i, (doc, metadata) in enumerate(zip(results['documents'][0], results['metadatas'][0]), 1):
            answer_parts.append(f"\n--- Document {i} ---")
            
            # Format key fields nicely
            for key, value in metadata.items():
                readable_key = key.replace('_', ' ').title()
                answer_parts.append(f"{readable_key}: {value}")
        
        return "\n".join(answer_parts), results['metadatas'][0]


def create_sample_data_file():
    """Create sample pharmacy claims JSON file"""
    sample_claims = [
        {
            "claim_id": "CLM001",
            "patient_name": "John Smith",
            "medication": "Lisinopril 10mg",
            "fill_date": "2024-01-15",
            "copay": 10.00,
            "total_cost": 35.50,
            "pharmacy": "Main Street Pharmacy"
        },
        {
            "claim_id": "CLM002",
            "patient_name": "Mary Davis",
            "medication": "Metformin 500mg",
            "fill_date": "2024-01-18",
            "copay": 15.00,
            "total_cost": 55.25,
            "pharmacy": "Central Pharmacy"
        }
    ]
    
    file_path = Path("data/sample_claims.json")
    file_path.parent.mkdir(exist_ok=True)
    
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(sample_claims, f, indent=2)
    
    return file_path


def main():
    print()
    print("=" * 70)
    print("EXAMPLE 7: RAG with Your Custom JSON Files")
    print("=" * 70)
    print()
    
    if not CHROMADB_AVAILABLE:
        print("⚠️  ERROR: Required libraries not installed")
        print()
        print("To run this example, install:")
        print("   pip install chromadb sentence-transformers torch")
        print()
        return
    
    # Check for custom JSON file
    if len(sys.argv) > 1:
        json_file = Path(sys.argv[1])
        if not json_file.exists():
            print(f"❌ File not found: {json_file}")
            return
    else:
        # Create sample data
        print("No JSON file specified. Creating sample data...")
        json_file = create_sample_data_file()
        print(f"✓ Created: {json_file}")
        print()
    
    # Initialize RAG
    print("🔧 Initializing RAG system...")
    rag = CustomJSONRAG()
    print()
    
    # Load documents
    print(f"📥 Loading documents from: {json_file}")
    documents = rag.load_json_file(json_file)
    count = rag.add_documents(documents)
    print(f"✓ Loaded {count} document(s)")
    print()
    
    # Show sample document
    print("Sample document structure:")
    print("-" * 70)
    print(json.dumps(documents[0], indent=2))
    print("-" * 70)
    print()
    
    # Interactive query
    print("🎮 Interactive Query Mode")
    print("-" * 70)
    print()
    print("Ask questions about your documents!")
    print("Type 'quit' to exit")
    print()
    
    while True:
        question = input("Your question: ").strip()
        
        if question.lower() in ['quit', 'exit', 'q']:
            break
        
        if not question:
            continue
        
        print()
        print("Searching...")
        results = rag.query(question, n_results=3)
        answer, docs = rag.format_answer(question, results)
        print()
        print("Answer:")
        print("=" * 70)
        print(answer)
        print("=" * 70)
        print()
    
    print()
    print("✅ Demo complete!")
    print()
    print("💡 To use your own JSON file:")
    print(f"   python {sys.argv[0]} your_file.json")
    print()


if __name__ == "__main__":
    main()

