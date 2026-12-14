import requests
import json

# Configuration
url = "http://127.0.0.1:8080/completion"
history_file = "chat_history.txt"

print("--- AI Chat Initialized. Type 'quit' to exit. ---")

while True:
    # 1. Get input from the user
    user_input = input("\nYou: ")
    if user_input.lower() == 'quit':
        break
    
    # 2. Prepare the payload
    payload = {
        "prompt": user_input,
        "n_predict": 100
    }
    
    # 3. Send the request
    try:
        response = requests.post(url, json=payload)
        ai_response = response.json()['content']
        
        print("AI:", ai_response)
        
        # 4. Save the interaction to a file
        with open(history_file, "a", encoding="utf-8") as f:
            f.write(f"User: {user_input}\n")
            f.write(f"AI: {ai_response}\n\n")
            
    except Exception as e:
        print("Error:", e)