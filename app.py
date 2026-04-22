import sys
from src.inference import predict

def print_header():
    print("\n" + "="*50)
    print("🧠 AI Complaint Auto-Routing System")
    print("="*50)

def print_result(result):
    print("\n📊 RESULT")
    print("-"*50)
    print(f"🚨 Priority        : {result['priority']}")
    print(f"⏱️  ETA (days)     : {result['eta_days']}")
    print(f"👨‍💼 Officer Assigned : {result['officer']}")
    
    print("\n🔍 Similar Complaints:")
    for i, comp in enumerate(result['similar_cases'], 1):
        print(f"{i}. {comp}")
    print("-"*50)

def validate_input(text, category):
    valid_categories = ["water", "road", "electricity", "sanitation"]
    
    if not text.strip():
        print("❌ Error: Complaint text cannot be empty.")
        return False
    
    if category.lower() not in valid_categories:
        print(f"❌ Error: Invalid category.")
        print(f"👉 Choose from: {', '.join(valid_categories)}")
        return False
    
    return True

def main():
    print_header()
    
    try:
        # Take input
        complaint_text = input("\n📝 Enter complaint: ").strip()
        category = input("📂 Enter category (water/road/electricity/sanitation): ").strip().lower()
        
        # Validate input
        if not validate_input(complaint_text, category):
            return
        
        print("\n⏳ Processing complaint...")
        
        # Run prediction
        result = predict(complaint_text, category)
        
        # Show result
        print_result(result)
    
    except KeyboardInterrupt:
        print("\n\n⚠️ Process interrupted by user.")
        sys.exit()
    
    except Exception as e:
        print("\n❌ Something went wrong!")
        print(f"Error: {str(e)}")

if __name__ == "__main__":
    main()