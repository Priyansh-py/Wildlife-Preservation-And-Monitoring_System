===========================================================
PROJECT: Wildlife Preservation and Monitoring System
DEVELOPER: Priyansh Soni (Final Year, CSE)
===========================================================

1. OVERVIEW
This system is a multi-modal AI platform designed for 24/7 wildlife 
surveillance. It features a Vision Pipeline for daytime monitoring 
and a Thermal Pipeline for nocturnal poaching detection.

2. PROJECT STRUCTURE
- app.py: Main Streamlit application interface.
- Image.py: Module for Vision Transformer (ViT) integration.
- models/: Contains .pth files (Weight files for AI models).
- training_notebooks/: Original .ipynb files showing model development.
- captured_data/: Local directory where field detections are stored.
- telemetry.db: SQLite database for logging detection history.

3. PREREQUISITES
Before running, ensure you have Python 3.8+ installed. 
Install required libraries using:
   pip install -r requirements.txt

Key libraries used: streamlit, torch, timm, google-generativeai, opencv-python.

4. CONFIGURATION
- API Keys: Place your Google Gemini and Hugging Face API keys in the '.env' file.
- Login Credentials: See 'secrets.toml' for Admin/Ranger usernames and passwords.

5. HOW TO RUN
1. Open your terminal/command prompt in the project folder.
2. Run the command:
   streamlit run app.py
3. The dashboard will open in your default web browser.

6. FEATURES
- Optical Pipeline: Hybrid CNN + MLP for species identification.
- Thermal Pipeline: ResNet34 + MLP for night-time poaching detection.
- Field Maps: Real-time GPS plotting via automated telemetry.
- AI Insights: Ecological data provided by Gemini 1.5 Flash.

