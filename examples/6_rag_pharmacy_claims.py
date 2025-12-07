"""
Example 6: RAG System for Pharmacy Claims
==========================================
A Retrieval-Augmented Generation system that learns from your pharmacy claims
JSON documents and answers questions about them.

What is RAG?
- Retrieval: Search your documents for relevant information
- Augmented: Add that info to the prompt
- Generation: LLM generates answer using your data

Technologies used:
- ChromaDB: Vector database (stores document embeddings)
- Sentence Transformers: Create embeddings
- GPT-2 or custom generation: Generate answers

Time to run: 30 seconds
Use case: Query your own documents with AI!

NOTE: Install required packages:
      pip install chromadb sentence-transformers torch
"""

try:
    import chromadb
    from chromadb.utils import embedding_functions
    import json
    from pathlib import Path
    CHROMADB_AVAILABLE = True
except ImportError:
    CHROMADB_AVAILABLE = False


# ============================================================================
# Sample Pharmacy Claims Data
# ============================================================================

SAMPLE_CLAIMS = [
    {
        "claim_id": "CLM001",
        "patient_name": "John Smith",
        "patient_id": "PT12345",
        "medication": "Lisinopril 10mg",
        "prescription_number": "RX789012",
        "fill_date": "2024-01-15",
        "quantity": 30,
        "days_supply": 30,
        "pharmacy_name": "Main Street Pharmacy",
        "prescriber": "Dr. Sarah Johnson",
        "copay": 10.00,
        "insurance_paid": 25.50,
        "total_cost": 35.50,
        "status": "Approved",
        "diagnosis_code": "I10",
        "diagnosis_description": "Essential hypertension"
    },
    {
        "claim_id": "CLM002",
        "patient_name": "Mary Davis",
        "patient_id": "PT67890",
        "medication": "Metformin 500mg",
        "prescription_number": "RX345678",
        "fill_date": "2024-01-18",
        "quantity": 60,
        "days_supply": 30,
        "pharmacy_name": "Central Pharmacy",
        "prescriber": "Dr. Michael Chen",
        "copay": 15.00,
        "insurance_paid": 40.25,
        "total_cost": 55.25,
        "status": "Approved",
        "diagnosis_code": "E11",
        "diagnosis_description": "Type 2 diabetes mellitus"
    },
    {
        "claim_id": "CLM003",
        "patient_name": "Robert Wilson",
        "patient_id": "PT24680",
        "medication": "Atorvastatin 20mg",
        "prescription_number": "RX901234",
        "fill_date": "2024-01-20",
        "quantity": 90,
        "days_supply": 90,
        "pharmacy_name": "Main Street Pharmacy",
        "prescriber": "Dr. Sarah Johnson",
        "copay": 20.00,
        "insurance_paid": 65.75,
        "total_cost": 85.75,
        "status": "Approved",
        "diagnosis_code": "E78.5",
        "diagnosis_description": "Hyperlipidemia"
    },
    {
        "claim_id": "CLM004",
        "patient_name": "Jennifer Brown",
        "patient_id": "PT13579",
        "medication": "Omeprazole 20mg",
        "prescription_number": "RX567890",
        "fill_date": "2024-01-22",
        "quantity": 30,
        "days_supply": 30,
        "pharmacy_name": "Downtown Pharmacy",
        "prescriber": "Dr. Emily White",
        "copay": 5.00,
        "insurance_paid": 18.50,
        "total_cost": 23.50,
        "status": "Approved",
        "diagnosis_code": "K21.9",
        "diagnosis_description": "Gastro-esophageal reflux disease"
    },
    {
        "claim_id": "CLM005",
        "patient_name": "James Martinez",
        "patient_id": "PT11223",
        "medication": "Albuterol Inhaler",
        "prescription_number": "RX223344",
        "fill_date": "2024-01-25",
        "quantity": 1,
        "days_supply": 30,
        "pharmacy_name": "Central Pharmacy",
        "prescriber": "Dr. Michael Chen",
        "copay": 25.00,
        "insurance_paid": 45.00,
        "total_cost": 70.00,
        "status": "Approved",
        "diagnosis_code": "J45.9",
        "diagnosis_description": "Asthma, unspecified"
    },
    {
        "claim_id": "CLM006",
        "patient_name": "Patricia Garcia",
        "patient_id": "PT99887",
        "medication": "Levothyroxine 50mcg",
        "prescription_number": "RX445566",
        "fill_date": "2024-01-28",
        "quantity": 30,
        "days_supply": 30,
        "pharmacy_name": "Main Street Pharmacy",
        "prescriber": "Dr. Sarah Johnson",
        "copay": 8.00,
        "insurance_paid": 12.00,
        "total_cost": 20.00,
        "status": "Approved",
        "diagnosis_code": "E03.9",
        "diagnosis_description": "Hypothyroidism"
    }
]


# ============================================================================
# RAG System Class
# ============================================================================

class PharmacyClaimsRAG:
    """RAG system for pharmacy claims"""
    
    def __init__(self):
        """Initialize the RAG system"""
        # Create ChromaDB client
        self.client = chromadb.Client()
        
        # Create or get collection
        self.collection = self.client.create_collection(
            name="pharmacy_claims",
            metadata={"description": "Pharmacy claims database"}
        )
        
        self.total_claims = 0  # Track total claims
        print("✓ RAG system initialized")
    
    def add_claims(self, claims):
        """Add pharmacy claims to the database"""
        documents = []
        metadatas = []
        ids = []
        
        for claim in claims:
            # Convert claim to searchable text
            doc_text = self._claim_to_text(claim)
            documents.append(doc_text)
            metadatas.append(claim)
            ids.append(claim["claim_id"])
        
        # Add to vector database
        self.collection.add(
            documents=documents,
            metadatas=metadatas,
            ids=ids
        )
        
        self.total_claims = len(claims)  # Track total
        print(f"✓ Added {len(claims)} claims to database")
    
    def _claim_to_text(self, claim):
        """Convert claim JSON to searchable text"""
        text = f"""
        Claim ID: {claim['claim_id']}
        Patient: {claim['patient_name']} (ID: {claim['patient_id']})
        Medication: {claim['medication']}
        Prescription Number: {claim['prescription_number']}
        Fill Date: {claim['fill_date']}
        Quantity: {claim['quantity']}
        Days Supply: {claim['days_supply']}
        Pharmacy: {claim['pharmacy_name']}
        Prescriber: {claim['prescriber']}
        Copay: ${claim['copay']:.2f}
        Insurance Paid: ${claim['insurance_paid']:.2f}
        Total Cost: ${claim['total_cost']:.2f}
        Status: {claim['status']}
        Diagnosis: {claim['diagnosis_description']} ({claim['diagnosis_code']})
        """
        return text.strip()
    
    def search(self, query, n_results=3):
        """Search for relevant claims"""
        results = self.collection.query(
            query_texts=[query],
            n_results=n_results
        )
        
        return results
    
    def query(self, question):
        """Answer a question about pharmacy claims"""
        # Determine how many results to return
        question_lower = question.lower()
        
        # If user wants "all" or wants count, return all claims
        wants_all = any(phrase in question_lower for phrase in [
            "all claims", "show all", "list all",
            "total claims", "how many", "count",
            "total cost", "sum of"
        ])
        
        if wants_all:
            n_results = self.total_claims
        else:
            n_results = 3  # Default for specific queries
        
        # Step 1: Retrieve relevant claims
        results = self.search(question, n_results=n_results)
        
        if not results['documents'][0]:
            return "No relevant claims found.", []
        
        # Step 2: Format the retrieved information
        context = "\n\n".join(results['documents'][0])
        
        # Step 3: Generate answer (simple template-based for now)
        answer = self._generate_answer(question, results['metadatas'][0], context, question)
        
        return answer, results['metadatas'][0]
    
    def _generate_answer(self, question, claims_metadata, context, original_question=""):
        """Generate answer from retrieved claims"""
        # Simple rule-based generation (you can replace with GPT-2/LLM)
        question_lower = original_question.lower()
        
        # Extract relevant information from claims
        answer_parts = []
        
        # Handle different query types
        if "count" in question_lower or "how many" in question_lower or "total claims" in question_lower:
            # Count query
            total_cost = sum(claim['total_cost'] for claim in claims_metadata)
            total_copay = sum(claim['copay'] for claim in claims_metadata)
            total_insurance = sum(claim['insurance_paid'] for claim in claims_metadata)
            
            answer_parts.append(f"📊 Total Claims Count: {len(claims_metadata)}\n")
            answer_parts.append(f"💰 Total Cost: ${total_cost:.2f}")
            answer_parts.append(f"   Patient Copay: ${total_copay:.2f}")
            answer_parts.append(f"   Insurance Paid: ${total_insurance:.2f}\n")
            answer_parts.append(f"\nDetails for all {len(claims_metadata)} claims:\n")
        elif "all claims" in question_lower or "show all" in question_lower or "list all" in question_lower:
            answer_parts.append(f"Showing all {len(claims_metadata)} claims:\n")
        else:
            answer_parts.append(f"Found {len(claims_metadata)} relevant claim(s):\n")
        
        for i, claim in enumerate(claims_metadata, 1):
            claim_summary = (
                f"\n{i}. Claim {claim['claim_id']}: "
                f"{claim['patient_name']} received {claim['medication']} "
                f"on {claim['fill_date']}. "
                f"Total cost: ${claim['total_cost']:.2f} "
                f"(Copay: ${claim['copay']:.2f}, Insurance: ${claim['insurance_paid']:.2f}). "
                f"Prescribed by {claim['prescriber']} at {claim['pharmacy_name']}. "
                f"Diagnosis: {claim['diagnosis_description']}."
            )
            answer_parts.append(claim_summary)
        
        return "\n".join(answer_parts)


# ============================================================================
# Main Demo
# ============================================================================

def demo_basic_queries(rag_system):
    """Demo basic queries"""
    print()
    print("=" * 70)
    print("DEMO: Basic Queries")
    print("=" * 70)
    print()
    
    queries = [
        "Total claims count",  # NEW: Shows count + all claims with totals
        "Show me all claims",  # NEW: Shows all 6 claims
        "What medications did John Smith receive?",
        "Which claims were filled at Main Street Pharmacy?",
        "What was prescribed by Dr. Sarah Johnson?",
    ]
    
    for i, query in enumerate(queries, 1):
        print(f"Query {i}: {query}")
        print("-" * 70)
        answer, claims = rag_system.query(query)
        print(answer)
        print()


def interactive_mode(rag_system):
    """Interactive query mode"""
    print()
    print("=" * 70)
    print("🎮 INTERACTIVE MODE")
    print("=" * 70)
    print()
    print("Ask questions about your pharmacy claims!")
    print()
    print("Example questions:")
    print("  • Total claims count  ← Returns count + totals!")
    print("  • Show me all claims  ← Returns ALL claims!")
    print("  • How many claims?    ← Count query")
    print("  • What medications did [patient name] receive?")
    print("  • Show me claims for [medication name]")
    print("  • Which claims were filled at [pharmacy name]?")
    print("  • Find claims by [doctor name]")
    print()
    print("Type 'quit' to exit")
    print()
    
    while True:
        question = input("Your question: ").strip()
        
        if question.lower() in ['quit', 'exit', 'q']:
            break
        
        if not question:
            continue
        
        print()
        print("Searching claims...")
        answer, claims = rag_system.query(question)
        print()
        print("Answer:")
        print("-" * 70)
        print(answer)
        print("-" * 70)
        print()


def main():
    print()
    print("=" * 70)
    print("EXAMPLE 6: RAG System for Pharmacy Claims")
    print("=" * 70)
    print()
    print("RAG = Retrieval-Augmented Generation")
    print()
    print("This system:")
    print("  1. Loads your pharmacy claims JSON documents")
    print("  2. Stores them in a vector database")
    print("  3. Answers questions about your specific claims")
    print()
    
    if not CHROMADB_AVAILABLE:
        print("⚠️  ERROR: Required libraries not installed")
        print()
        print("To run this example, install:")
        print("   pip install chromadb sentence-transformers torch")
        print()
        return
    
    # Step 1: Initialize RAG system
    print("🔧 Step 1: Initializing RAG system...")
    rag = PharmacyClaimsRAG()
    print()
    
    # Step 2: Load claims
    print("📥 Step 2: Loading pharmacy claims...")
    print(f"   Loading {len(SAMPLE_CLAIMS)} sample claims")
    rag.add_claims(SAMPLE_CLAIMS)
    print()
    
    # Step 3: Demo queries
    demo_basic_queries(rag)
    
    # Step 4: Interactive mode
    choice = input("Try interactive mode? (y/n): ").strip().lower()
    if choice == 'y':
        interactive_mode(rag)
    
    print()
    print("=" * 70)
    print("✅ RAG Demo Complete!")
    print("=" * 70)
    print()
    print("💡 What just happened?")
    print()
    print("   1. LOADED: Your pharmacy claims JSON documents")
    print("   2. EMBEDDED: Converted to numerical vectors")
    print("   3. STORED: In ChromaDB vector database")
    print("   4. QUERIED: Asked questions in natural language")
    print("   5. RETRIEVED: Found relevant claims")
    print("   6. GENERATED: Created answers from YOUR data")
    print()
    print("🎯 This is RAG (Retrieval-Augmented Generation)!")
    print()
    print("   Traditional AI: Only knows training data")
    print("   RAG AI: Knows YOUR specific documents! ✨")
    print()
    print("📊 The RAG Pipeline:")
    print()
    print("   User Question")
    print("        ↓")
    print("   Search Vector Database")
    print("        ↓")
    print("   Find Relevant Claims")
    print("        ↓")
    print("   Generate Answer Using Those Claims")
    print("        ↓")
    print("   Return Answer + Sources")
    print()
    print("🚀 Next Steps:")
    print("   • Add your own JSON files")
    print("   • Use GPT-2 for better answers")
    print("   • Add more documents")
    print("   • Deploy as web API")
    print()
    print("📚 This is how ChatGPT plugins, enterprise AI, and")
    print("   custom AI assistants work!")
    print()


if __name__ == "__main__":
    main()

