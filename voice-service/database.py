#!/usr/bin/env python3
"""
Database layer for Voice Service using Supabase
"""

from datetime import datetime, timezone
from typing import List, Dict, Optional, Any
from supabase import create_client, Client
from pydantic import BaseModel

from config import Config


class Message(BaseModel):
    id: Optional[str] = None
    role: str
    content: str
    created_at: Optional[str] = None
    conversation_id: Optional[str] = None


class DatabaseManager:
    """Manages persistence with Supabase"""

    def __init__(self, config: Config):
        self.config = config
        self.client: Optional[Client] = None
        self.enabled = False

        if config.persistence.enabled and config.persistence.supabase_url and config.persistence.supabase_key:
            try:
                self.client = create_client(
                    config.persistence.supabase_url,
                    config.persistence.supabase_key
                )
                self.enabled = True
                print(f"✅ Supabase connected: {config.persistence.supabase_url}")
            except Exception as e:
                print(f"❌ Failed to connect to Supabase: {e}")
                self.enabled = False
        else:
            print("ℹ️ Persistence disabled (Supabase not configured)")

    async def get_history(self, conversation_id: str = "default") -> List[Dict[str, str]]:
        """Get conversation history"""
        if not self.enabled:
            return []

        try:
            # Check if conversation exists, if not create it
            # For simplicity, we assume "default" conversation for single user
            # In a real multi-user app, we would manage conversation IDs

            response = self.client.table("messages") \
                .select("*") \
                .eq("conversation_id", conversation_id) \
                .order("created_at") \
                .execute()

            history = []
            for record in response.data:
                history.append({
                    "role": record["role"],
                    "content": record["content"]
                })

            return history

        except Exception as e:
            print(f"Error fetching history: {e}")
            return []

    async def save_message(self, role: str, content: str, conversation_id: str = "default"):
        """Save a message to history"""
        if not self.enabled:
            return

        try:
            data = {
                "conversation_id": conversation_id,
                "role": role,
                "content": content,
                "created_at": datetime.now(timezone.utc).isoformat()
            }

            self.client.table("messages").insert(data).execute()

        except Exception as e:
            print(f"Error saving message: {e}")

    async def clear_history(self, conversation_id: str = "default"):
        """Clear conversation history"""
        if not self.enabled:
            return

        try:
            self.client.table("messages") \
                .delete() \
                .eq("conversation_id", conversation_id) \
                .execute()

        except Exception as e:
            print(f"Error clearing history: {e}")
