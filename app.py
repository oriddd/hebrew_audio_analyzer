from googletrans import Translator
import gradio as gr
import librosa
import numpy as np
import os
import re
import shutil
import soundfile as sf
import tempfile
import torch
import warnings
import whisper
import datetime
from pydub import AudioSegment
from transformers import WhisperProcessor, WhisperForConditionalGeneration

# Suppress warnings
warnings.filterwarnings("ignore")

SAMPLING_RATE = 16000
general_model_name = 'large-v2'
# Updated model name to v2-d4
hebrew_model_name = 'ivrit-ai/whisper-v2-d4'

# Better device detection for macOS
if torch.backends.mps.is_available():
    device = "mps"  # Apple Silicon GPU
    print("Using Apple Silicon GPU (MPS)")
elif torch.cuda.is_available():
    device = "cuda:0"
    print("Using CUDA GPU")
else:
    device = "cpu"
    print("Using CPU")

print(f"Loading models on device: {device}")

# Load models with error handling
try:
    general_model = whisper.load_model(general_model_name, device="cpu")  # Whisper models work better on CPU for macOS
    if device == "mps":
        # MPS doesn't work well with whisper models, keep on CPU
        print("Note: Whisper model kept on CPU for stability")
except Exception as e:
    print(f"Error loading general model: {e}")
    general_model = None

try:
    hebrew_processor = WhisperProcessor.from_pretrained(hebrew_model_name)
    if device == "mps":
        # For MPS, load to CPU first then move
        hebrew_model = WhisperForConditionalGeneration.from_pretrained(hebrew_model_name)
        hebrew_model = hebrew_model.to("cpu")  # Keep on CPU for stability on macOS
        device_for_hebrew = "cpu"
    else:
        hebrew_model = WhisperForConditionalGeneration.from_pretrained(hebrew_model_name).to(device)
        device_for_hebrew = device
except Exception as e:
    print(f"Error loading Hebrew model: {e}")
    print("Trying alternative loading method...")
    try:
        # Alternative: try loading with lower precision
        hebrew_processor = WhisperProcessor.from_pretrained(hebrew_model_name)
        hebrew_model = WhisperForConditionalGeneration.from_pretrained(
            hebrew_model_name, 
            torch_dtype=torch.float32
        ).to("cpu")
        device_for_hebrew = "cpu"
    except Exception as e2:
        print(f"Failed to load Hebrew model: {e2}")
        hebrew_processor = None
        hebrew_model = None
        device_for_hebrew = "cpu"

translator = Translator()

def is_hebrew(text):
    return bool(re.search(r'[\u0590-\u05FF]', text))

def is_arabic(text):
    return bool(re.search(r'[\u0600-\u06FF]', text))

def format_text(text):
    if is_hebrew(text):
        return f'<div style="text-align: right; direction: rtl;">{text}</div>'
    elif is_arabic(text):
        return f'<div style="text-align: left; direction: rtl;">{text}</div>'
    else:
        return f'<div style="text-align: left; direction: ltr;">{text}</div>'

def get_audio_length(audio_file_path):
    try:
        audio = AudioSegment.from_file(audio_file_path)
        return len(audio) / 1000.0
    except Exception as e:
        print(f"Error getting audio length: {e}")
        # Fallback to librosa
        y, sr = librosa.load(audio_file_path, sr=None)
        return len(y) / sr

def split_lines(text, max_line_length=40):
    words = text.split()
    lines = []
    current_line = []

    for word in words:
        if len(' '.join(current_line + [word])) <= max_line_length:
            current_line.append(word)
        else:
            lines.append(' '.join(current_line))
            current_line = [word]
    
    if current_line:
        lines.append(' '.join(current_line))
    
    return lines

def format_srt_entry(segment_id, start_time, end_time, lines):
    srt_entry = f"{segment_id}\n{start_time} --> {end_time}\n" + "\n".join(lines) + "\n\n"
    return srt_entry

def transcribe_with_model(audio_file_path, model_choice):
    if model_choice == 'General Model':
        if general_model is None:
            return {"segments": [{"start": 0, "end": 1, "text": "General model not available"}]}
        return transcribe_with_general_model(audio_file_path)
    else:
        if hebrew_model is None:
            return {"segments": [{"start": 0, "end": 1, "text": "Hebrew model not available"}]}
        return transcribe_with_hebrew_model(audio_file_path)

def transcribe_with_general_model(audio_file_path):
    try:
        # Load audio with librosa for better compatibility
        audio_data, sample_rate = librosa.load(audio_file_path, sr=None)
        
        # Convert to 16kHz if needed
        if sample_rate != 16000:
            audio_data = librosa.resample(audio_data, orig_sr=sample_rate, target_sr=16000)
            sample_rate = 16000
        
        # Ensure audio is in the right format
        audio_numpy = audio_data.astype(np.float32)
        
        # Save to temporary file
        temp_file_name = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmpfile:
                temp_file_name = tmpfile.name
                sf.write(temp_file_name, audio_numpy, 16000)

            transcription_result = general_model.transcribe(temp_file_name, language="he")
            return transcription_result
        finally:
            if temp_file_name and os.path.exists(temp_file_name):
                os.remove(temp_file_name)
    except Exception as e:
        print(f"Error in general model transcription: {e}")
        return {"segments": [{"start": 0, "end": 1, "text": f"Transcription error: {str(e)}"}]}

def transcribe_with_hebrew_model(audio_file_path):
    if hebrew_model is None or hebrew_processor is None:
        return {"segments": [{"start": 0, "end": 1, "text": "Hebrew model not available"}]}
    
    try:
        audio, sr = librosa.load(audio_file_path, sr=SAMPLING_RATE)
        audio_numpy = np.array(audio)
        temp_dir = tempfile.mkdtemp()
        transcribed_segments = []

        # Process in 30-second chunks
        chunk_duration = 30
        for i in range(0, len(audio_numpy), SAMPLING_RATE * chunk_duration):
            chunk = audio_numpy[i:i + SAMPLING_RATE * chunk_duration]
            chunk_path = os.path.join(temp_dir, f"chunk_{i // (SAMPLING_RATE * chunk_duration)}.wav")
            sf.write(chunk_path, chunk, samplerate=SAMPLING_RATE)
            
            # Process chunk
            input_features = hebrew_processor(chunk, sampling_rate=SAMPLING_RATE, return_tensors="pt").input_features
            
            # Move to appropriate device
            if device_for_hebrew != "cpu":
                input_features = input_features.to(device_for_hebrew)
            
            # Generate with error handling
            with torch.no_grad():
                predicted_ids = hebrew_model.generate(input_features, num_beams=5)
            
            chunk_text = hebrew_processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
            transcribed_segments.append({
                "start": i / SAMPLING_RATE,
                "end": min((i + SAMPLING_RATE * chunk_duration) / SAMPLING_RATE, len(audio_numpy) / SAMPLING_RATE),
                "text": chunk_text,
                "id": i // (SAMPLING_RATE * chunk_duration)
            })

        shutil.rmtree(temp_dir)
        return {"segments": transcribed_segments}
    except Exception as e:
        print(f"Error in Hebrew model transcription: {e}")
        return {"segments": [{"start": 0, "end": 1, "text": f"Transcription error: {str(e)}"}]}

def translate_text(text, target_lang):
    if not text.strip():
        return ""
    
    try:
        translations = {
            'Hebrew': 'he', 
            'English': 'en', 
            'Spanish': 'es', 
            'French': 'fr', 
            'German': 'de', 
            'Portuguese': 'pt', 
            'Arabic': 'ar'
        }
        translated_text = translator.translate(text, dest=translations[target_lang]).text
        return translated_text
    except Exception as e:
        print(f"Translation error: {e}")
        return text  # Return original text if translation fails

def split_text_into_paragraphs_by_sentence(text, max_sentences_per_paragraph=5):
    # Split the text into sentences using a regular expression
    sentences = re.split(r'(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?)\s', text)
    paragraphs = []
    current_paragraph = []

    for sentence in sentences:
        current_paragraph.append(sentence)
        if len(current_paragraph) >= max_sentences_per_paragraph:
            paragraphs.append(' '.join(current_paragraph))
            current_paragraph = []

    if current_paragraph:
        paragraphs.append(' '.join(current_paragraph))

    return paragraphs

def split_text_into_parts(text, num_parts):
    if num_parts <= 0:
        return [text]
    
    words = text.split()
    if not words:
        return [""] * num_parts
    
    avg_words_per_part = max(1, len(words) // num_parts)
    parts = []
    for i in range(num_parts):
        part = ' '.join(words[i * avg_words_per_part:(i + 1) * avg_words_per_part])
        parts.append(part)
    
    # Add remaining words to last part
    if len(words) > num_parts * avg_words_per_part:
        remaining = ' '.join(words[num_parts * avg_words_per_part:])
        if parts:
            parts[-1] += ' ' + remaining
        else:
            parts.append(remaining)
    
    return parts

def transcribe_and_translate(audio_file, target_language, model_choice, generate_srt_checkbox):
    if not audio_file:
        return format_text("Please upload an audio file")
    
    if not target_language:
        return format_text("Please choose a Target Language")

    try:
        audio_length = get_audio_length(audio_file)
    except Exception as e:
        print(f"Error getting audio length: {e}")
        audio_length = 0

    # Device info
    if torch.cuda.is_available():
        print("GPU is available")
        gpu_info = torch.cuda.get_device_properties(0)
        print(f"GPU name: {gpu_info.name}")
    elif torch.backends.mps.is_available():
        print("Apple Silicon GPU (MPS) is available")
    else:
        print("Using CPU")

    try:
        # Get transcription based on model choice
        if model_choice == 'General Model':
            if general_model is None:
                return format_text("General model not available. Please check installation.")
            
            transcription_result = transcribe_with_general_model(audio_file)
            segments = transcription_result.get('segments', [])
            
            if not segments:
                return format_text("No transcription segments found")
            
            return process_general_model_output(segments, target_language, generate_srt_checkbox, audio_length)
        else:
            if hebrew_model is None:
                return format_text("Hebrew model not available. Please check installation.")
            
            # For Hebrew model, we use both models for better timing
            general_transcription_result = None
            if general_model is not None and generate_srt_checkbox:
                try:
                    general_transcription_result = transcribe_with_general_model(audio_file)
                except:
                    pass
            
            hebrew_transcription_result = transcribe_with_hebrew_model(audio_file)
            
            return process_hebrew_model_output(
                hebrew_transcription_result.get('segments', []),
                general_transcription_result.get('segments', []) if general_transcription_result else [],
                target_language,
                generate_srt_checkbox,
                audio_length
            )
    except Exception as e:
        return format_text(f"Error during transcription: {str(e)}")

def process_general_model_output(segments, target_language, generate_srt, audio_length):
    transcribed_text = ' '.join([segment['text'] for segment in segments])
    
    if generate_srt:
        srt_content = generate_srt_from_segments(segments, target_language)
        
        os.makedirs("output", exist_ok=True)
        srt_file_path = os.path.join("output", "output.srt")
        with open(srt_file_path, "w", encoding="utf-8") as srt_file:
            srt_file.write(srt_content)
        
        srt_html = format_srt_for_display(srt_content)
        return f"Audio Length: {audio_length:.1f} seconds\n\n" + format_text(srt_html)
    else:
        paragraphs = split_text_into_paragraphs_by_sentence(transcribed_text)
        translated_paragraphs = [translate_text(p, target_language) for p in paragraphs]
        
        os.makedirs("output", exist_ok=True)
        result_file_path = os.path.join("output", "result.txt")
        with open(result_file_path, "w", encoding="utf-8") as result_file:
            result_file.write('\n\n'.join(translated_paragraphs))
        
        html_paragraphs = ''.join([f'<p>{p}</p>' for p in translated_paragraphs])
        return f"Audio Length: {audio_length:.1f} seconds\n\n" + format_text(html_paragraphs)

def process_hebrew_model_output(hebrew_segments, general_segments, target_language, generate_srt, audio_length):
    transcribed_text = ' '.join([segment['text'] for segment in hebrew_segments])
    
    if generate_srt and general_segments:
        # Use general model timings with Hebrew model text
        srt_content = generate_srt_with_timing_alignment(hebrew_segments, general_segments, target_language)
    elif generate_srt:
        # Use Hebrew model segments directly
        srt_content = generate_srt_from_segments(hebrew_segments, target_language)
    else:
        # Regular text output
        paragraphs = split_text_into_paragraphs_by_sentence(transcribed_text)
        translated_paragraphs = [translate_text(p, target_language) for p in paragraphs]
        
        os.makedirs("output", exist_ok=True)
        result_file_path = os.path.join("output", "result.txt")
        with open(result_file_path, "w", encoding="utf-8") as result_file:
            result_file.write('\n\n'.join(translated_paragraphs))
        
        html_paragraphs = ''.join([f'<p>{p}</p>' for p in translated_paragraphs])
        return f"Audio Length: {audio_length:.1f} seconds\n\n" + format_text(html_paragraphs)
    
    if generate_srt:
        os.makedirs("output", exist_ok=True)
        srt_file_path = os.path.join("output", "output.srt")
        with open(srt_file_path, "w", encoding="utf-8") as srt_file:
            srt_file.write(srt_content)
        
        srt_html = format_srt_for_display(srt_content)
        return f"Audio Length: {audio_length:.1f} seconds\n\n" + format_text(srt_html)

def generate_srt_from_segments(segments, target_language):
    srt_content = ""
    segment_id = 1
    
    for segment in segments:
        start_time = str(datetime.timedelta(seconds=segment['start'])).split(".")[0] + ',000'
        end_time = str(datetime.timedelta(seconds=segment['end'])).split(".")[0] + ',000'
        
        text = segment['text'].strip()
        if text:
            translated_text = translate_text(text, target_language)
            lines = split_lines(translated_text, max_line_length=40)
            
            for i in range(0, len(lines), 2):
                chunk_lines = lines[i:i+2]
                srt_entry = format_srt_entry(segment_id, start_time, end_time, chunk_lines)
                srt_content += srt_entry
                segment_id += 1
    
    return srt_content

def generate_srt_with_timing_alignment(hebrew_segments, general_segments, target_language):
    # Combine Hebrew text
    hebrew_text = ' '.join([s['text'] for s in hebrew_segments])
    
    # Split Hebrew text to match general segments count
    hebrew_parts = split_text_into_parts(hebrew_text, len(general_segments))
    
    srt_content = ""
    segment_id = 1
    
    for i, general_segment in enumerate(general_segments):
        start_time = str(datetime.timedelta(seconds=general_segment['start'])).split(".")[0] + ',000'
        end_time = str(datetime.timedelta(seconds=general_segment['end'])).split(".")[0] + ',000'
        
        text = hebrew_parts[i] if i < len(hebrew_parts) else ""
        if text.strip():
            translated_text = translate_text(text, target_language)
            lines = split_lines(translated_text, max_line_length=40)
            
            for j in range(0, len(lines), 2):
                chunk_lines = lines[j:j+2]
                srt_entry = format_srt_entry(segment_id, start_time, end_time, chunk_lines)
                srt_content += srt_entry
                segment_id += 1
    
    return srt_content

def format_srt_for_display(srt_content):
    html_content = ""
    for line in srt_content.split('\n'):
        if line.strip():
            html_content += f"<div>{line}</div>"
        else:
            html_content += "<br/>"
    return html_content

# Gradio Interface
title = "Hebrew Audio Transcription and Translation"
description = """
Transcribe Hebrew audio using either OpenAI Whisper or Ivrit-AI models.
- General Model: whisper-large-v2 (better for mixed content)
- Hebrew Model: ivrit-ai/whisper-v2-d4 (optimized for Hebrew)

Note: Running on macOS with Python 3.9.6
"""

interface = gr.Interface(
    fn=transcribe_and_translate,
    inputs=[
        gr.Audio(type="filepath", label="Upload Audio File"),
        gr.Dropdown(
            choices=['Hebrew', 'English', 'Spanish', 'French', 'German', 'Portuguese', 'Arabic'], 
            label="Target Language", 
            value='Hebrew'
        ),
        gr.Dropdown(
            choices=['General Model', 'Hebrew Model'], 
            label="Model Choice", 
            value='Hebrew Model'
        ),
        gr.Checkbox(label="Generate SRT File", value=False)
    ],
    outputs=gr.HTML(label="Transcription / Translation / SRT Result"),
    title=title,
    description=description,
    examples=[
        [None, "English", "Hebrew Model", False],
        [None, "Hebrew", "General Model", True],
    ]
)

# Custom CSS for RTL languages
interface.css = """
    #output_text, #output_text * {
        text-align: right !important;
        direction: rtl !important;
    }
"""

if __name__ == "__main__":
    print("Starting Gradio interface...")
    print(f"Models loaded: General={general_model is not None}, Hebrew={hebrew_model is not None}")
    interface.launch(share=False, debug=True)