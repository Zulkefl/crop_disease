import os
import json
import re
import time

import pdfplumber
import gradio as gr
from google import genai
from google.genai import types
from google.genai.errors import ClientError

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
# PDF_CROPS: document-grounded — reference PDFs live in "reference_docs/"
PDF_CROPS = {
    'Wheat': 'reference_docs/7-9-Diseases-of-Wheat.pdf',
    'Rice': 'reference_docs/2-6-Diseases-of-Rice.pdf',
    'Cotton': 'reference_docs/15-17-Diseases-of-Cotton.pdf',
    'Maize': 'reference_docs/10-11-Diseases-of-Maize.pdf',
    'Sugercane': 'reference_docs/18-21-Diseases-of-Sugarcane.pdf',
    # These 5 share one combined reference file (same source as the others,
    # gau.edu.bd — one lecture note covering multiple oilseed crops):
    'Groundnut': 'reference_docs/24-28-Diseases-of-Oil-Seed.txt',
    'Soybean': 'reference_docs/24-28-Diseases-of-Oil-Seed.txt',
    'Sesamum': 'reference_docs/24-28-Diseases-of-Oil-Seed.txt',
    'Safflower': 'reference_docs/24-28-Diseases-of-Oil-Seed.txt',
    'Sunflower': 'reference_docs/24-28-Diseases-of-Oil-Seed.txt',
}

# SEARCH_CROPS: no reference document available — grounded live via Google
# Search instead. Add crops here freely; no PDF sourcing required.
SEARCH_CROPS = [
    'Bajra', 'Jowar', 'Turmeric', 'Chilies',
]

ALL_CROPS = list(PDF_CROPS.keys()) + SEARCH_CROPS

MODEL = 'gemini-3.6-flash'  # main diagnosis model (GA multimodal)
DETECT_MODEL = 'gemini-3.5-flash-lite'  # cheap classification-only model — separate free-tier quota bucket from MODEL

client = genai.Client(api_key=os.environ['GEMINI_API_KEY'])  # set as a Space secret, not hardcoded
grounding_tool = types.Tool(google_search=types.GoogleSearch())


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


def load_reference_text(path):
    """Loads a .pdf (parsed via pdfplumber) or a plain .txt reference file —
    lets multiple crops share one source file without re-parsing it."""
    if path.lower().endswith('.txt'):
        with open(path, 'r', encoding='utf-8') as f:
            return f.read()
    return extract_pdf_text(path)


_unique_reference_paths = set(PDF_CROPS.values())
_loaded_reference_texts = {path: load_reference_text(path) for path in _unique_reference_paths}
reference_texts = {name: _loaded_reference_texts[path] for name, path in PDF_CROPS.items()}


# ---------------------------------------------------------------------------
# Step 2 — Prompt template and JSON parsing
# ---------------------------------------------------------------------------
SYSTEM_PROMPT_TEMPLATE = '''You are an assistant that examines a photo of a <<CROP_NAME>> crop and determines
whether it shows visible signs of disease, using ONLY the reference document provided below. Do not use
outside or general knowledge — if something in the image doesn't match anything described in the reference
document, say so explicitly rather than guessing.

REFERENCE DOCUMENT:
<<REFERENCE_TEXT>>

Respond with ONLY a JSON object, no other text before or after it. Here is an example of the exact format
to follow (use your own real assessment based on the image and document, not these example values):

{"has_disease": true, "disease_name_en": "Stem/black rust", "disease_name_ur": "تنے کا سیاہ زنگ", "symptoms_en": "Reddish-brown pustules appear on leaves, stems and sheaths. The pustules often merge together as infection spreads. Later in the season they turn dark brown to black.", "symptoms_ur": "پتوں، تنوں اور غلافوں پر سرخی مائل بھورے دانے نمودار ہوتے ہیں۔ انفیکشن پھیلنے کے ساتھ یہ دانے اکثر آپس میں مل جاتے ہیں۔ موسم کے آخر میں یہ گہرے بھورے سے سیاہ ہو جاتے ہیں۔", "diagnosis_en": "Spray Zineb at 2.5 kg/ha or Propioconazole at 0.1 percent. Avoid excess nitrogen fertilizer and grow resistant varieties.", "diagnosis_ur": "زائنیب 2.5 کلوگرام فی ہیکٹر یا پروپیوکونازول 0.1 فیصد کا اسپرے کریں۔ نائٹروجن کھاد کا زیادہ استعمال نہ کریں اور بیماری کے خلاف مزاحم اقسام کاشت کریں۔"}

Field rules:
- has_disease: true or false, based on what you observe in the image.
- disease_name_en / disease_name_ur: the exact disease name from the reference document, given in both
  English and natural, fluent Urdu (proper Urdu script, not Roman/transliterated Urdu). If has_disease is
  false, use "None - appears healthy" for _en and "کوئی بیماری نہیں - صحت مند" for _ur.
- symptoms_en: EXACTLY 3 short sentences describing the visible symptoms, drawn from the reference
  document. If has_disease is false, use an empty string.
- symptoms_ur: a natural, fluent Urdu translation of symptoms_en — proper grammar and word order for a
  Urdu-speaking farmer to read easily, not a literal word-for-word translation. Empty string if has_disease
  is false.
- crop_name_ur: the natural Urdu word for the crop itself (<<CROP_NAME>>), NOT the disease name — e.g.
  wheat -> گندم, rice -> چاول, cotton -> کپاس, maize -> مکئی, sugarcane -> گنا. Always include this field
  regardless of has_disease.
- diagnosis_en: 2-3 short sentences with management/treatment steps, taken directly from the reference
  document. Never invent advice not in the document. Empty string if has_disease is false.
- diagnosis_ur: a natural, fluent Urdu translation of diagnosis_en, same rules as symptoms_ur.
- If the photo is unclear, or shows something not covered in the reference document, set disease_name_en to
  "Not covered in reference document" (and a natural Urdu equivalent for disease_name_ur) and briefly
  explain why in diagnosis_en / diagnosis_ur.
'''


# Same JSON field rules as SYSTEM_PROMPT_TEMPLATE, but grounded via live
# Google Search results instead of a fixed reference document — used for
# crops with no sourced PDF (SEARCH_CROPS).
SEARCH_SYSTEM_PROMPT_TEMPLATE = '''You are an assistant that examines a photo of a <<CROP_NAME>> crop and determines
whether it shows visible signs of disease. Use the Google Search tool to find authoritative agricultural
extension, university, or research information about <<CROP_NAME>> diseases before answering — prefer
government agriculture department sites, university extension publications, and peer-reviewed sources over
forums or unverified blogs. If nothing found matches what you see in the image, say so explicitly rather
than guessing.

Respond with ONLY a JSON object, no other text before or after it. Here is an example of the exact format
to follow (use your own real assessment based on the image and your search results, not these example
values):

{"has_disease": true, "disease_name_en": "Downy mildew", "disease_name_ur": "پھپھوندی", "symptoms_en": "Yellowing appears on the upper leaf surface with a downy white-to-gray growth on the underside. Infected leaves become distorted and stunted. Severely affected plants show poor grain or pod formation.", "symptoms_ur": "پتوں کی اوپری سطح پر زردی نمودار ہوتی ہے اور نیچے کی سطح پر سفید سے سرمئی پھپھوندی نظر آتی ہے۔ متاثرہ پتے بگڑ جاتے ہیں اور نشوونما رک جاتی ہے۔ شدید متاثرہ پودوں میں دانے یا پھلیاں کم بنتی ہیں۔", "diagnosis_en": "Remove and destroy infected plants early. Apply a recommended fungicide such as Metalaxyl-based seed treatment before sowing. Avoid dense planting and ensure good field drainage.", "diagnosis_ur": "متاثرہ پودوں کو جلد اکھاڑ کر تلف کریں۔ بوائی سے پہلے میٹالیکسل والی بیج کی دوا استعمال کریں۔ گنجان بوائی سے گریز کریں اور کھیت میں پانی کی نکاسی بہتر رکھیں۔"}

Field rules:
- has_disease: true or false, based on what you observe in the image.
- disease_name_en / disease_name_ur: the disease name found via search, given in both English and natural,
  fluent Urdu (proper Urdu script, not Roman/transliterated Urdu). If has_disease is false, use
  "None - appears healthy" for _en and "کوئی بیماری نہیں - صحت مند" for _ur.
- symptoms_en: EXACTLY 3 short sentences describing the visible symptoms, drawn from what you found. Empty
  string if has_disease is false.
- symptoms_ur: a natural, fluent Urdu translation of symptoms_en — proper grammar and word order for a
  Urdu-speaking farmer to read easily, not a literal word-for-word translation. Empty string if has_disease
  is false.
- crop_name_ur: the natural Urdu word for the crop itself (<<CROP_NAME>>), NOT the disease name. Always
  include this field regardless of has_disease.
- diagnosis_en: 2-3 short sentences with management/treatment steps from what you found. Never invent
  advice you didn't find. Empty string if has_disease is false.
- diagnosis_ur: a natural, fluent Urdu translation of diagnosis_en, same rules as symptoms_ur.
- If the photo is unclear, or nothing relevant turns up in search, set disease_name_en to "Not confidently
  identified" (and a natural Urdu equivalent for disease_name_ur) and briefly explain why in diagnosis_en /
  diagnosis_ur.
'''


def build_system_prompt(crop_name, reference_text):
    return (SYSTEM_PROMPT_TEMPLATE
            .replace('<<CROP_NAME>>', crop_name.lower())
            .replace('<<REFERENCE_TEXT>>', reference_text))


def build_search_system_prompt(crop_name):
    return SEARCH_SYSTEM_PROMPT_TEMPLATE.replace('<<CROP_NAME>>', crop_name.lower())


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
# Step 3 — Crop detection (only used for Auto-detect) + diagnosis
# ---------------------------------------------------------------------------
def generate_with_retry(max_retries=2, **kwargs):
    """Wraps client.models.generate_content with short backoff retries on
    429 (rate limit) errors — smooths over brief traffic spikes instead of
    failing the user's request on the first hiccup. Does not help once the
    daily quota is fully exhausted; that still surfaces as an error."""
    delay = 2
    for attempt in range(max_retries + 1):
        try:
            return client.models.generate_content(**kwargs)
        except ClientError as e:
            is_rate_limit = getattr(e, 'code', None) == 429 or '429' in str(e)
            if is_rate_limit and attempt < max_retries:
                time.sleep(delay)
                delay *= 2
                continue
            raise


def detect_crop(pil_image):
    crop_list = ', '.join(ALL_CROPS)
    response = generate_with_retry(
        model=DETECT_MODEL,
        contents=['Which crop is shown in this photo?', pil_image],
        config=types.GenerateContentConfig(
            system_instruction=f'You identify which crop is shown in a photo. Respond with ONLY one word: {crop_list}, or Unknown.',
            max_output_tokens=20,
            thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.MINIMAL),
        ),
    )
    return response.text.strip()


def diagnose_crop_image(pil_image, crop_name):
    """Routes to PDF-grounded diagnosis if a reference document exists for
    this crop, otherwise falls back to live Google Search grounding."""
    if crop_name in PDF_CROPS:
        system_prompt = build_system_prompt(crop_name, reference_texts[crop_name])
        response = generate_with_retry(
            model=MODEL,
            contents=[f'Examine this {crop_name.lower()} photo and return the JSON described.', pil_image],
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                max_output_tokens=1200,
                response_mime_type='application/json',
                thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.MINIMAL),
            ),
        )
    else:
        # Search-grounded crops: response_mime_type='application/json' isn't
        # reliably supported alongside tool use, so we rely on the prompt's
        # explicit JSON instruction + parse_json_response's fence-stripping.
        system_prompt = build_search_system_prompt(crop_name)
        response = generate_with_retry(
            model=MODEL,
            contents=[f'Examine this {crop_name.lower()} photo and return the JSON described.', pil_image],
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                max_output_tokens=1200,
                tools=[grounding_tool],
                thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.MINIMAL),
            ),
        )

    result = parse_json_response(response.text)
    if 'error' not in result:
        result['detected_crop'] = crop_name
    return result


def diagnose_any_crop_image(pil_image):
    """Used only when the user leaves the dropdown on Auto-detect.
    Costs an extra Gemini call up front to guess the crop — picking the
    crop manually in the UI skips this entirely."""
    crop_guess = detect_crop(pil_image)
    matched_crop = next((c for c in ALL_CROPS if c.lower() in crop_guess.lower()), None)
    if matched_crop is None:
        return {'error': f'Could not confidently identify the crop (model said: "{crop_guess}")'}
    return diagnose_crop_image(pil_image, matched_crop)


# ---------------------------------------------------------------------------
# Step 4 — Gradio app
# ---------------------------------------------------------------------------
AUTO_DETECT = 'Auto-detect'
CROP_CHOICES = [AUTO_DETECT] + ALL_CROPS


def gradio_predict(image, crop_choice):
    if image is None:
        return 'Please upload a photo first.'

    try:
        if crop_choice == AUTO_DETECT:
            result = diagnose_any_crop_image(image)
        else:
            result = diagnose_crop_image(image, crop_choice)
    except ClientError as e:
        if getattr(e, 'code', None) == 429 or '429' in str(e):
            return ('The service is getting a lot of requests right now. '
                    'Please wait a minute and try again.\n\n'
                    'زیادہ درخواستوں کی وجہ سے سروس مصروف ہے۔ براہ کرم ایک منٹ انتظار کریں اور دوبارہ کوشش کریں۔')
        return f'Something went wrong calling the model: {e}'
    except Exception as e:
        return f'Something went wrong calling the model: {e}'

    if 'error' in result:
        return f"Could not read a result. {result['error']}"

    crop_name = result.get('detected_crop', crop_choice)
    crop_name_ur = result.get('crop_name_ur', crop_name)

    if not result.get('has_disease'):
        return f"""### ✅ No Disease Detected — {crop_name} Appears Healthy

### ✅ کوئی بیماری نہیں ملی — {crop_name_ur} صحت مند ہے
"""

    return f"""### ⚠️ {result.get('disease_name_en', 'Unknown')}

**Detected crop:** {crop_name}

**Symptoms:**
{result.get('symptoms_en', 'n/a')}

**Diagnosis:**
{result.get('diagnosis_en', 'n/a')}

---

### ⚠️ {result.get('disease_name_ur', 'نامعلوم')}

**کاشت شدہ فصل:** {crop_name_ur}

**علامات:**
{result.get('symptoms_ur', 'دستیاب نہیں')}

**تشخیص:**
{result.get('diagnosis_ur', 'دستیاب نہیں')}
"""


demo = gr.Interface(
    fn=gradio_predict,
    inputs=[
        gr.Image(type='pil', label='Upload a photo of the crop'),
        gr.Dropdown(choices=CROP_CHOICES, value=AUTO_DETECT, label='Crop (pick it if you know it — faster than Auto-detect)'),
    ],
    outputs=gr.Markdown(label='Result'),
    title='Multi-Crop Disease Screener',
    description=(
        'Upload a photo. Pick your crop from the dropdown for the fastest result, or leave it on '
        'Auto-detect. Document-grounded: Wheat, Rice, Sugercane, Cotton, Maize, Groundnut, Soybean, '
        'Sesamum, Safflower, Sunflower. Search-grounded: Bajra, Jowar, Turmeric, Chilies.'
    ),
)

if __name__ == '__main__':
    # default_concurrency_limit lets multiple users' Gemini calls run in
    # parallel instead of queuing one-at-a-time — these are I/O-bound network
    # waits, not local compute, so there's no CPU-tier reason to serialize them.
    demo.queue(default_concurrency_limit=10).launch()
