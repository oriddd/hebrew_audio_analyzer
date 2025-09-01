from deep_translator import GoogleTranslator
import gradio as gr
import librosa
import numpy as np
import os
import re
import shutil
import soundfile as sf
import tempfile
import torch
import datetime
from pydub import AudioSegment
from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration
import whisper

SAMPLING_RATE = 16000
general_model_name = 'large-v2'
hebrew_model_name = 'ivrit-ai/whisper-v2-d4'
device = "cuda:0" if torch.cuda.is_available() else "cpu"

# Initialize models with error handling
print(f"Using device: {device}")
print("Loading models...")

try:
    general_model = whisper.load_model(general_model_name, device=device)
    print("General model loaded successfully")
except Exception as e:
    print(f"Error loading general model: {e}")
    general_model = None

try:
    hebrew_feature_extractor = WhisperFeatureExtractor.from_pretrained("openai/whisper-large-v2")
    print("Hebrew feature extractor loaded successfully")
except Exception as e:
    print(f"Error loading Hebrew feature extractor: {e}")
    hebrew_feature_extractor = None

try:
    hebrew_model = WhisperForConditionalGeneration.from_pretrained(hebrew_model_name)
    hebrew_model = hebrew_model.to(device)
    print("Hebrew model loaded successfully")
except Exception as e:
    print(f"Error loading Hebrew model: {e}")
    hebrew_model = None

def is_hebrew(text):
    return bool(re.search(r'[\u0590-\u05FF]', text))

def is_arabic(text):
    return bool(re.search(r'[\u0600-\u06FF]', text))

def format_text(text):
    if is_hebrew(text):
        return f'<div style="text-align: right; direction: rtl; font-family: Arial, sans-serif;">{text}</div>'
    elif is_arabic(text):
        return f'<div style="text-align: right; direction: rtl; font-family: Arial, sans-serif;">{text}</div>'
    else:
        return f'<div style="text-align: left; direction: ltr; font-family: Arial, sans-serif;">{text}</div>'

def get_audio_length(audio_file_path):
    try:
        audio = AudioSegment.from_file(audio_file_path)
        return len(audio) / 1000.0
    except Exception as e:
        print(f"Error getting audio length: {e}")
        return 0.0

def split_lines(text, max_line_length=40):
    if not text:
        return []
    words = text.split()
    lines = []
    current_line = []

    for word in words:
        if len(' '.join(current_line + [word])) <= max_line_length:
            current_line.append(word)
        else:
            if current_line:
                lines.append(' '.join(current_line))
            current_line = [word]
    
    if current_line:
        lines.append(' '.join(current_line))
    
    return lines

def format_srt_entry(segment_id, start_time, end_time, lines):
    if not lines:
        return ""
    srt_entry = f"{segment_id}\n{start_time} --> {end_time}\n" + "\n".join(lines) + "\n\n"
    return srt_entry

def transcribe_with_general_model(audio_file_path):
    if general_model is None:
        raise Exception("General model not loaded")
    
    try:
        print("Processing audio with general model...")
        transcription_result = general_model.transcribe(audio_file_path, language="he")
        return transcription_result
    except Exception as e:
        print(f"Error in general model transcription: {e}")
        return {"segments": []}

def transcribe_with_hebrew_model(audio_file_path):
    if hebrew_model is None or hebrew_feature_extractor is None:
        raise Exception("Hebrew model or feature extractor not loaded")
    
    try:
        print("Processing audio with Hebrew model...")
        audio, sr = librosa.load(audio_file_path, sr=SAMPLING_RATE)
        audio_numpy = np.array(audio)
        temp_dir = tempfile.mkdtemp()
        transcribed_segments = []

        # Process in 30-second chunks
        chunk_length = SAMPLING_RATE * 30
        for i in range(0, len(audio_numpy), chunk_length):
            chunk = audio_numpy[i:i + chunk_length]
            chunk_path = os.path.join(temp_dir, f"chunk_{i // chunk_length}.wav")
            sf.write(chunk_path, chunk, samplerate=SAMPLING_RATE)
            
            # Process with Hebrew model
            input_features = hebrew_feature_extractor(chunk, sampling_rate=SAMPLING_RATE, return_tensors="pt").input_features.to(device)
            predicted_ids = hebrew_model.generate(input_features, num_beams=5, max_length=448)
            chunk_text = hebrew_feature_extractor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
            
            transcribed_segments.append({
                "start": i / SAMPLING_RATE,
                "end": min((i + chunk_length) / SAMPLING_RATE, len(audio_numpy) / SAMPLING_RATE),
                "text": chunk_text,
                "id": i // chunk_length
            })

        shutil.rmtree(temp_dir)
        return {"segments": transcribed_segments}
    except Exception as e:
        print(f"Error in Hebrew model transcription: {e}")
        return {"segments": []}

def translate_text(text, target_lang):
    lang_map = {
        'Hebrew': 'he',
        'English': 'en',
        'Spanish': 'es',
        'French': 'fr',
        'German': 'de',
        'Portuguese': 'pt',
        'Arabic': 'ar'
    }
    target_code = lang_map.get(target_lang, 'en')
    
    if not text or not text.strip():
        return text
    
    try:
        translated_text = GoogleTranslator(source='auto', target=target_code).translate(text)
        return translated_text if translated_text else text
    except Exception as e:
        print(f"Translation error: {e}")
        return text

def split_text_into_paragraphs_by_sentence(text, max_sentences_per_paragraph=5):
    if not text:
        return []
    # Split the text into sentences using a regular expression
    sentences = re.split(r'(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?)\s', text)
    paragraphs = []
    current_paragraph = []

    for sentence in sentences:
        if sentence.strip():  # Skip empty sentences
            current_paragraph.append(sentence.strip())
            if len(current_paragraph) >= max_sentences_per_paragraph:
                paragraphs.append(' '.join(current_paragraph))
                current_paragraph = []

    if current_paragraph:
        paragraphs.append(' '.join(current_paragraph))

    return paragraphs

def split_text_into_parts(text, num_parts):
    if not text:
        return [""] * max(1, num_parts)
    
    words = text.split()
    if not words:
        return [""] * max(1, num_parts)
    
    num_parts = max(1, num_parts)  # ensure no division by zero
    avg_words_per_part = max(1, len(words) // num_parts)
    parts = []

    for i in range(num_parts):
        start_index = i * avg_words_per_part
        end_index = (i + 1) * avg_words_per_part if i < num_parts - 1 else len(words)
        part = ' '.join(words[start_index:end_index])
        parts.append(part)

    return parts

def transcribe_and_translate(audio_file, target_language, model_choice, generate_srt_checkbox):
    if not audio_file:
        return format_text("Please upload an audio file")
    
    if not target_language:
        return format_text("Please choose a Target Language")

    try:
        audio_length = get_audio_length(audio_file)
        print(f"Processing audio file: {audio_file}, length: {audio_length}s")

        # Always transcribe with the general model to get accurate timestamps
        print("Transcribing with general model for timestamps...")
        general_transcription_result = transcribe_with_general_model(audio_file)
        general_segments = general_transcription_result.get('segments', [])
        
        if not general_segments:
            return format_text("Error: Could not transcribe audio. Please check the audio file format.")
        
        total_general_duration = sum([segment['end'] - segment['start'] for segment in general_segments])

        # Calculate proportional timings
        proportional_timings = []
        cumulative_duration = 0.0
        for general_segment in general_segments:
            general_duration = general_segment['end'] - general_segment['start']
            proportional_duration = (general_duration / total_general_duration) * audio_length if total_general_duration > 0 else 0
            proportional_timings.append((cumulative_duration, cumulative_duration + proportional_duration))
            cumulative_duration += proportional_duration

        if model_choice == 'General Model':
            return process_general_model(general_segments, target_language, generate_srt_checkbox, audio_length, proportional_timings)
        else:
            return process_hebrew_model(audio_file, target_language, generate_srt_checkbox, audio_length, proportional_timings)

    except Exception as e:
        print(f"Error in transcribe_and_translate: {e}")
        return format_text(f"Error processing audio: {str(e)}")

def process_general_model(general_segments, target_language, generate_srt_checkbox, audio_length, proportional_timings):
    try:
        transcribed_text = ' '.join([segment['text'] for segment in general_segments])

        if generate_srt_checkbox:
            srt_content = ""
            segment_id = 1
            max_line_length = 40

            for i, (start_time_seconds, end_time_seconds) in enumerate(proportional_timings):
                if i < len(general_segments):
                    text = general_segments[i]['text']
                else:
                    text = ""

                if not text.strip():
                    continue

                lines = split_lines(text, max_line_length=max_line_length)
                if lines:
                    start_time = str(datetime.timedelta(seconds=start_time_seconds)).split(".")[0] + ',000'
                    end_time = str(datetime.timedelta(seconds=end_time_seconds)).split(".")[0] + ',000'
                    translated_lines = [translate_text(line, target_language) for line in lines]
                    
                    srt_entry = format_srt_entry(segment_id, start_time, end_time, translated_lines)
                    if srt_entry:
                        srt_content += srt_entry
                        segment_id += 1

            os.makedirs("output", exist_ok=True)
            srt_file_path = os.path.join("output", "output.srt")
            with open(srt_file_path, "w", encoding="utf-8") as srt_file:
                srt_file.write(srt_content)

            srt_html_content = srt_content.replace('\n', '<br>')
            return format_text(f"Audio Length: {audio_length:.2f} seconds<br><br>{srt_html_content}")
        else:
            paragraphs = split_text_into_paragraphs_by_sentence(transcribed_text)
            translated_paragraphs = [translate_text(paragraph, target_language) for paragraph in paragraphs]
            final_text = '\n\n'.join(translated_paragraphs)
            html_paragraphs = ''.join([f'<p>{paragraph}</p>' for paragraph in translated_paragraphs])
            
            os.makedirs("output", exist_ok=True)
            result_file_path = os.path.join("output", "result.txt")
            with open(result_file_path, "w", encoding="utf-8") as result_file:
                result_file.write(final_text)
            
            return format_text(f"Audio Length: {audio_length:.2f} seconds<br><br>{html_paragraphs}")
    except Exception as e:
        print(f"Error in process_general_model: {e}")
        return format_text(f"Error processing with general model: {str(e)}")

def process_hebrew_model(audio_file, target_language, generate_srt_checkbox, audio_length, proportional_timings):
    try:
        print("Transcribing with Hebrew model...")
        hebrew_transcription_result = transcribe_with_hebrew_model(audio_file)
        hebrew_segments = hebrew_transcription_result.get('segments', [])
        
        if not hebrew_segments:
            return format_text("Error: Hebrew model could not transcribe the audio.")
        
        transcribed_text = ' '.join([segment['text'] for segment in hebrew_segments])

        if generate_srt_checkbox:
            hebrew_text_parts = split_text_into_parts(transcribed_text, len(proportional_timings))
            srt_content = ""
            segment_id = 1
            max_line_length = 40

            for i, (start_time_seconds, end_time_seconds) in enumerate(proportional_timings):
                if i < len(hebrew_text_parts):
                    text = hebrew_text_parts[i]
                else:
                    text = ""

                if not text.strip():
                    continue

                lines = split_lines(text, max_line_length=max_line_length)
                if lines:
                    start_time = str(datetime.timedelta(seconds=start_time_seconds)).split(".")[0] + ',000'
                    end_time = str(datetime.timedelta(seconds=end_time_seconds)).split(".")[0] + ',000'
                    translated_lines = [translate_text(line, target_language) for line in lines]

                    srt_entry = format_srt_entry(segment_id, start_time, end_time, translated_lines)
                    if srt_entry:
                        srt_content += srt_entry
                        segment_id += 1

            os.makedirs("output", exist_ok=True)
            srt_file_path = os.path.join("output", "output.srt")
            with open(srt_file_path, "w", encoding="utf-8") as srt_file:
                srt_file.write(srt_content)

            srt_html_content = srt_content.replace('\n', '<br>')
            return format_text(f"Audio Length: {audio_length:.2f} seconds<br><br>{srt_html_content}")
        else:
            paragraphs = split_text_into_paragraphs_by_sentence(transcribed_text)
            translated_paragraphs = [translate_text(paragraph, target_language) for paragraph in paragraphs]
            final_text = '\n\n'.join(translated_paragraphs)
            html_paragraphs = ''.join([f'<p>{paragraph}</p>' for paragraph in translated_paragraphs])
            
            os.makedirs("output", exist_ok=True)
            result_file_path = os.path.join("output", "result.txt")
            with open(result_file_path, "w", encoding="utf-8") as result_file:
                result_file.write(final_text)
            
            return format_text(f"Audio Length: {audio_length:.2f} seconds<br><br>{html_paragraphs}")
    except Exception as e:
        print(f"Error in process_hebrew_model: {e}")
        return format_text(f"Error processing with Hebrew model: {str(e)}")

# Create Gradio interface using Blocks
title = "Hebrew Speech-to-Text Transcription and Translation"
description = "Using whisper-large-v2 and ivrit-ai/whisper-v2-d4 models"

with gr.Interface(title=title, theme=gr.themes.Soft()) as demo:
    gr.Markdown(f"# {title}")
    gr.Markdown(description)
    
    with gr.Row():
        with gr.Column(scale=1):
            audio_input = gr.Audio(type="filepath", label="Upload Audio File")
            target_lang = gr.Dropdown(
                choices=['Hebrew', 'English', 'Spanish', 'French', 'German', 'Portuguese', 'Arabic'], 
                label="Target Language", 
                value='Hebrew'
            )
            model_choice = gr.Dropdown(
                choices=['General Model', 'Hebrew Model'], 
                label="Model Choice", 
                value='Hebrew Model'
            )
            generate_srt = gr.Checkbox(label="Generate SRT File", value=False)
            submit_btn = gr.Button("Transcribe & Translate", variant="primary")
        
        with gr.Column(scale=2):
            output = gr.HTML(label="Result", elem_classes=["output-html"])
    
    submit_btn.click(
        fn=transcribe_and_translate,
        inputs=[audio_input, target_lang, model_choice, generate_srt],
        outputs=output
    )

if __name__ == "__main__":
    print("Starting Gradio interface...")
    demo.launch(share=True, debug=True)