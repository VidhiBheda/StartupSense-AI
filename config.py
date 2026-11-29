"""
config.py - Centralized environment configuration
Loads API keys and settings from .env file securely.
"""

import os
from dotenv import load_dotenv

# Load .env file (only in local development; on cloud use platform secrets)
load_dotenv()

# Groq API
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL   = os.getenv("GROQ_MODEL", "llama3-8b-8192")

# App settings
APP_NAME     = "StartupSense AI"
APP_VERSION  = "2.0.0"
DATA_PATH    = "data/india_startup.csv"
USERS_FILE   = "data/users.json"
