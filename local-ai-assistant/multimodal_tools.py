# multimodal_tools.py

from transformers import BlipProcessor, BlipForConditionalGeneration
import torch
from PIL import Image
import whisper
import os

# Initialize BLIP for image captioning
device = "cuda" if torch.cuda.is_available() else "cpu"
blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to(device)

# Initialize Whisper for audio transcription
whisper_model = whisper.load_model("base")

def image_caption(image_path: str) -> str:
    """
    Generate a caption for an image using BLIP model.
    """
    if not os.path.exists(image_path):
        return "❌ Image file not found."

    try:
        raw_image = Image.open(image_path).convert('RGB')
        inputs = blip_processor(raw_image, return_tensors="pt").to(device)
        out = blip_model.generate(**inputs)
        caption = blip_processor.decode(out[0], skip_special_tokens=True)
        return f"🖼️ Image Caption: {caption}"
    except Exception as e:
        return f"❌ Error in image captioning: {str(e)}"

def transcribe_audio(audio_path: str) -> str:
    """
    Transcribe speech from an audio file using Whisper model.
    """
    if not os.path.exists(audio_path):
        return "❌ Audio file not found."

    try:
        result = whisper_model.transcribe(audio_path)
        return f"📝 Transcription: {result['text']}"
    except Exception as e:
        return f"❌ Error in audio transcription: {str(e)}"
