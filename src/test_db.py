import asyncio
import os
from dotenv import load_dotenv
from motor.motor_asyncio import AsyncIOMotorClient

async def test_connection():
    # Load the environment variables
    load_dotenv()
    uri = os.getenv("MONGO_URI")
    
    if not uri:
        print("[Error] MONGO_URI is missing from your .env file!")
        return

    # Hide password in output for security
    safe_uri = uri.split('@')[-1] if '@' in uri else uri
    print(f"[Info] Attempting to connect to: {safe_uri}")
    print("[Info] Waiting for server response...")
    
    try:
        # Connect to MongoDB with a 5-second timeout
        client = AsyncIOMotorClient(uri, serverSelectionTimeoutMS=5000)
        
        # Issue the 'ping' command to the admin database
        await client.admin.command('ping')
        
        print("\n[SUCCESS] Pinged your deployment.")
        print("[SUCCESS] You are successfully connected to MongoDB Atlas!")
    except Exception as e:
        print("\n[FAILED] TO CONNECT!")
        print(f"Error Details: {e}")

if __name__ == "__main__":
    asyncio.run(test_connection())
