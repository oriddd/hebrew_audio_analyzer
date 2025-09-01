#!/bin/bash

echo "==================================="
echo "Hebrew Whisper Setup for macOS"
echo "==================================="

# Check Python version
python_version=$(python3 --version 2>&1 | grep -oE '[0-9]+\.[0-9]+\.[0-9]+')
echo "Python version: $python_version"

# Check if we're on Apple Silicon
if [[ $(uname -m) == 'arm64' ]]; then
    echo "Detected Apple Silicon Mac"
    IS_ARM=true
else
    echo "Detected Intel Mac"
    IS_ARM=false
fi

# Install system dependencies
echo ""
echo "Installing system dependencies..."
echo "Please enter your password if prompted:"

# Check if Homebrew is installed
if ! command -v brew &> /dev/null; then
    echo "Homebrew not found. Installing Homebrew..."
    /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
fi

# Install ffmpeg (required for audio processing)
if ! command -v ffmpeg &> /dev/null; then
    echo "Installing ffmpeg..."
    brew install ffmpeg
else
    echo "ffmpeg already installed"
fi

# Install portaudio (for pyaudio if needed)
if ! brew list portaudio &> /dev/null; then
    echo "Installing portaudio..."
    brew install portaudio
else
    echo "portaudio already installed"
fi

# Create virtual environment
echo ""
echo "Creating virtual environment..."
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo "Virtual environment created"
else
    echo "Virtual environment already exists"
fi

# Activate virtual environment
source venv/bin/activate

# Upgrade pip
echo ""
echo "Upgrading pip..."
pip install --upgrade pip setuptools wheel

# Install PyTorch with appropriate backend
echo ""
echo "Installing PyTorch..."
if [ "$IS_ARM" = true ]; then
    # For Apple Silicon
    pip install torch torchvision torchaudio
else
    # For Intel Macs
    pip install torch torchvision torchaudio
fi

# Install other requirements
echo ""
echo "Installing requirements..."
pip install -r requirements.txt

# Download the Hebrew model weights (optional - will download on first use anyway)
echo ""
echo "Pre-downloading model weights (this may take a while)..."
python3 -c "
from transformers import WhisperProcessor, WhisperForConditionalGeneration
import whisper

print('Downloading Hebrew model...')
try:
    processor = WhisperProcessor.from_pretrained('ivrit-ai/whisper-v2-d4')
    model = WhisperForConditionalGeneration.from_pretrained('ivrit-ai/whisper-v2-d4')
    print('Hebrew model downloaded successfully')
except Exception as e:
    print(f'Warning: Could not download Hebrew model: {e}')
    print('The model will be downloaded on first use')

print('Downloading general Whisper model...')
try:
    model = whisper.load_model('large-v2')
    print('General model downloaded successfully')
except Exception as e:
    print(f'Warning: Could not download general model: {e}')
    print('The model will be downloaded on first use')
"

# Create output directory
mkdir -p output

echo ""
echo "==================================="
echo "Setup complete!"
echo ""
echo "To run the application:"
echo "1. Activate the virtual environment: source venv/bin/activate"
echo "2. Run the app: python app.py"
echo ""
echo "The app will open in your browser at http://localhost:7860"
echo "==================================="