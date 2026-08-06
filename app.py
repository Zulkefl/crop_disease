import os
import base64
import io
import json
import re

import pdfplumber
import gradio as gr
from PIL import Image
from groq import Groq


import spaces

@spaces.GPU
def _zerogpu_placeholder():
    """Not actually used — ZeroGPU hardware requires at least one
    @spaces.GPU function to exist at startup. This app's real inference
    runs on Groq's servers, not locally, so this function does nothing."""
    return None
# ---------------------------------------------------------------------------
# Config — reference PDFs live in a "reference_docs" folder inside this repo
# ---------------------------------------------------------------------------
CROPS = {
    'Wheat': 'reference_docs/7-9-Diseases-of-Wheat.pdf',
    'Rice': 'reference_docs/2-6-Diseases-of-Rice.pdf',
    'Cotton': 'reference_docs/15-17-Diseases-of-Cotton.pdf',
    'Maize': 'reference_docs/10-11-Diseases-of-Maize.pdf',
}

MODEL = 'qwen/qwen3.6-27b'  # current Groq multimodal (vision + text) model

client = Groq(api_key=os.environ['GROQ_API_KEY'])  # set as a Space secret, not hardcoded


# ---------------------------------------------------------------------------
# Step 1 — Load all reference PDFs as text once, when the app starts
# ---------------------------------------------------------------------------
def extract_pdf_text(pdf_path):
    all_text = []
    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            text = page.extract_text()
            if text:
                all_text.append(f'--- Page {page_num} ---\n{text}')
    return '\n\n'.join(all_text)


reference_texts = {name: extract_pdf_text(path) for name, path in CROPS.items()}


# ---------------------------------------------------------------------------
# Step 2 — Image encoding
# ---------------------------------------------------------------------------
def encode_image(pil_image, max_dimension=768):
    img = pil_image.convert('RGB')
    img.thumbnail((max_dimension, max_dimension))
    buffer = io.BytesIO()
    img.save(buffer, format='JPEG', quality=85)
    return base64.b64encode(buffer.getvalue()).decode('utf-8')


# ---------------------------------------------------------------------------
# Step 3 — Prompt template and JSON parsing
# ---------------------------------------------------------------------------
SYSTEM_PROMPT_TEMPLATE = '''You are an assistant that examines a photo of a <<CROP_NAME>> crop and determines
whether it shows visible signs of disease, using ONLY the reference document provided below. Do not use
outside or general knowledge — if something in the image doesn't match anything described in the reference
document, say so explicitly rather than guessing.

REFERENCE DOCUMENT:
<<REFERENCE_TEXT>>

Respond with ONLY a JSON object, no other text before or after it. Here is an example of the exact format
to follow (use your own real assessment based on the image and document, not these example values):

{"has_disease": true, "disease_name": "Stem/black rust", "symptoms": "Reddish-brown pustules appear on leaves, stems and sheaths. The pustules often merge together as infection spreads. Later in the season they turn dark brown to black.", "diagnosis": "Spray Zineb at 2.5 kg/ha or Propioconazole at 0.1 percent. Avoid excess nitrogen fertilizer and grow resistant varieties."}

Field rules:
- has_disease: true or false, based on what you observe in the image.
- disease_name: the exact disease name as it appears in the reference document, if has_disease is true.
  If has_disease is false, use the exact string "None - appears healthy".
- symptoms: EXACTLY 3 short sentences describing the visible symptoms, drawn from the reference document's
  description of this disease. If has_disease is false, use an empty string.
- diagnosis: 2-3 short sentences with management/treatment steps, taken directly from the reference
  document. Never invent advice not in the document. If has_disease is false, use an empty string.
- If the photo is unclear, or shows something not covered in the reference document, set disease_name to
  "Not covered in reference document" and briefly explain why in diagnosis.
'''


def build_system_prompt(crop_name, reference_text):
    return (SYSTEM_PROMPT_TEMPLATE
            .replace('<<CROP_NAME>>', crop_name.lower())
            .replace('<<REFERENCE_TEXT>>', reference_text))


def parse_json_response(raw):
    text = raw.strip()
    text = re.sub(r'^```(?:json)?\s*', '', text)
    text = re.sub(r'```\s*$', '', text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find('{'), text.rfind('}')
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                pass
        return {'error': 'Model did not return valid JSON', 'raw_output': raw}


# ---------------------------------------------------------------------------
# Step 4 — Crop detection + diagnosis
# ---------------------------------------------------------------------------
def detect_crop(b64_image):
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {'role': 'system', 'content': 'You identify which crop is shown in a photo. Respond with ONLY one word: Wheat, Rice, Cotton, Maize, or Unknown.'},
            {
                'role': 'user',
                'content': [
                    {'type': 'text', 'text': 'Which crop is shown in this photo?'},
                    {'type': 'image_url', 'image_url': {'url': f'data:image/jpeg;base64,{b64_image}'}},
                ],
            },
        ],
        temperature=0.1,
        max_completion_tokens=20,
        reasoning_effort='none',
    )
    return response.choices[0].message.content.strip()


def diagnose_crop_image(b64_image, crop_name):
    reference_text = reference_texts[crop_name]
    system_prompt = build_system_prompt(crop_name, reference_text)
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {'role': 'system', 'content': system_prompt},
            {
                'role': 'user',
                'content': [
                    {'type': 'text', 'text': f'Examine this {crop_name.lower()} photo and return the JSON described.'},
                    {'type': 'image_url', 'image_url': {'url': f'data:image/jpeg;base64,{b64_image}'}},
                ],
            },
        ],
        temperature=0.2,
        max_completion_tokens=800,
        reasoning_effort='none',
    )
    raw = response.choices[0].message.content
    return parse_json_response(raw)


def diagnose_any_crop_image(pil_image):
    b64_image = encode_image(pil_image)
    crop_guess = detect_crop(b64_image)
    matched_crop = next((c for c in CROPS if c.lower() in crop_guess.lower()), None)
    if matched_crop is None:
        return {'error': f'Could not confidently identify the crop (model said: "{crop_guess}")'}
    result = diagnose_crop_image(b64_image, matched_crop)
    result['detected_crop'] = matched_crop
    return result


# ---------------------------------------------------------------------------
# Step 5 — Gradio app
# ---------------------------------------------------------------------------
def gradio_predict(image):
    if image is None:
        return "Please upload a photo first."

    try:
        result = diagnose_any_crop_image(image)
    except Exception as e:
        return f"Something went wrong calling the model: {e}"

    if 'error' in result:
        return f"Could not read a result. {result['error']}"

    crop_name = result.get('detected_crop', 'Crop')

    if not result.get('has_disease'):
        return f"### ✅ No Disease Detected — {crop_name} Appears Healthy"

    return f"""### ⚠️ {result.get('disease_name', 'Unknown')}
**Detected crop:** {crop_name}

**Symptoms:**
{result.get('symptoms', 'n/a')}

**Diagnosis:**
{result.get('diagnosis', 'n/a')}
"""

demo = gr.Interface(
    fn=gradio_predict,
    inputs=gr.Image(type='pil', label='Upload a photo of the crop'),
    outputs=gr.Markdown(label='Result'),
    title='Multi-Crop Disease Screener (Document-Grounded)',
    description='Upload a photo — the crop is detected automatically. Supports Wheat, Rice, Cotton, and Maize.',
)

if __name__ == '__main__':
    demo.launch()
