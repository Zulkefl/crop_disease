import asyncio
import base64
import functools
import json
import logging
import os
import re
import time
import concurrent.futures
import uuid
import warnings
from datetime import datetime, timedelta, timezone

import arabic_reshaper
from bidi.algorithm import get_display
import edge_tts
from fpdf import FPDF
from google import genai
from google.genai import types
from google.genai.errors import ClientError
import gradio as gr
import pdfplumber
from pydantic import BaseModel

# Suppress pdfminer font warnings in container logs
logging.getLogger('pdfminer').setLevel(logging.ERROR)
warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Config & References
# ---------------------------------------------------------------------------
PDF_CROPS = {
    'Bajra': 'reference_docs/bajra_diseases_field_guide.pdf',
    'Barley': 'reference_docs/Barley-Disease-plantvillage.pdf',
    'Chili': 'reference_docs/chili_diseases_field_guide.pdf',
    'Coriander': 'reference_docs/Criander-disease-PlantVillage.pdf',
    'Cotton': 'reference_docs/15-17-Diseases-of-Cotton.pdf',
    'Gram': 'reference_docs/Gram-Disease-PLantVillage.pdf',
    'Groundnut': 'reference_docs/groundnut_disease_diagnostic_guide.pdf',
    'Jowar': 'reference_docs/jowar_crop_diseases_guide.pdf',
    'Maize': 'reference_docs/10-11-Diseases-of-Maize.pdf',
    'Mustard': 'reference_docs/Mustard-Diseases-PlantVillage.pdf',
    'Oilseed': 'reference_docs/24-28-Diseases-of-Oil-Seed.pdf',
    'Onion': 'reference_docs/Onion-Disease-Plantvillage.pdf',
    'Potato': 'reference_docs/Potato-Disease-plantvillage.pdf',
    'Rice': 'reference_docs/2-6-Diseases-of-Rice.pdf',
    'Safflower': 'reference_docs/24-28-Diseases-of-safflower.pdf',
    'Sesamum': 'reference_docs/22-12--Diseases-of-Sesamum.pdf',
    'Soybean': 'reference_docs/Soybean-diseasePlantVillage.pdf',
    'Sugarcane': 'reference_docs/18-21-Diseases-of-Sugarcane.pdf',
    'Sunflower': 'reference_docs/Diseases_of_Sunflower_Guide.pdf',
    'Tobacco': 'reference_docs/Tobacco-disease-PlantVillage.pdf',
    'Tomato': 'reference_docs/Tomato-Disease-PlantVillage.pdf',
    'Turmeric': 'reference_docs/turmeric_diseases_field_guide.pdf',
    'Wheat': 'reference_docs/7-9-Diseases-of-Wheat.pdf',
}

CROP_SEASON = {
    'Bajra': 'Kharif',
    'Barley': 'Rabi',
    'Chili': 'Kharif',
    'Coriander': 'Rabi',
    'Cotton': 'Kharif',
    'Gram': 'Rabi',
    'Groundnut': 'Kharif',
    'Jowar': 'Kharif',
    'Maize': 'Kharif',
    'Mustard': 'Rabi',
    'Oilseed': 'Kharif',
    'Onion': 'Rabi',
    'Potato': 'Rabi',
    'Rice': 'Kharif',
    'Safflower': 'Kharif',
    'Sesamum': 'Kharif',
    'Soybean': 'Kharif',
    'Sugarcane': 'Kharif',
    'Sunflower': 'Kharif',
    'Tobacco': 'Rabi',
    'Tomato': 'Rabi',
    'Turmeric': 'Kharif',
    'Wheat': 'Rabi',
}

ALL_CROPS = sorted(list(PDF_CROPS.keys()))
MODEL = 'gemini-3.6-flash'

client = genai.Client(api_key=os.environ.get('GEMINI_API_KEY', ''))

FONTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fonts')
URDU_FONT_PATH = os.path.join(FONTS_DIR, 'NotoNastaliqUrdu-Regular.ttf')
BASKERVILLE_REGULAR_PATH = os.path.join(FONTS_DIR, 'LibreBaskerville-Regular.ttf')
BASKERVILLE_BOLD_PATH = os.path.join(FONTS_DIR, 'LibreBaskerville-Bold.ttf')

REPORTS_DIR = '/tmp/crop_disease_reports'
os.makedirs(REPORTS_DIR, exist_ok=True)
LOG_PATH = '/tmp/crop_disease_reports/diagnosis_log.jsonl'

PKT = timezone(timedelta(hours=5))

VOICE_EN = "en-US-AvaNeural"
VOICE_UR = "ur-PK-UzmaNeural"

# ---------------------------------------------------------------------------
# Text-to-Speech (TTS) Setup & Bilingual Loading Audio
# ---------------------------------------------------------------------------
LOADING_ANNOUNCEMENT_EN = "Your crop photo is being analyzed by our AI diagnostic model. Please wait while we process your request."
LOADING_ANNOUNCEMENT_UR = "آپ کی فصل کی تصویر کا تجزیہ جاری ہے۔ براہ کرم کچھ دیر انتظار فرمائیں۔"
LOADING_AUDIO_PATH = os.path.join(REPORTS_DIR, 'loading_announcement_bilingual.mp3')

def generate_speech(text: str, voice: str, filepath: str):
    async def _generate():
        communicate = edge_tts.Communicate(text, voice, rate="-5%")
        await communicate.save(filepath)

    try:
        asyncio.run(_generate())
        return filepath
    except Exception as e:
        print(f"TTS Generation Error ({voice}): {e}")
        return None

def pregenerate_loading_audio():
    if not os.path.exists(LOADING_AUDIO_PATH):
        path_en = os.path.join(REPORTS_DIR, 'loading_en.mp3')
        path_ur = os.path.join(REPORTS_DIR, 'loading_ur.mp3')
        
        generate_speech(LOADING_ANNOUNCEMENT_EN, VOICE_EN, path_en)
        generate_speech(LOADING_ANNOUNCEMENT_UR, VOICE_UR, path_ur)
        
        try:
            if os.path.exists(path_en) and os.path.exists(path_ur):
                with open(path_en, 'rb') as f_en, open(path_ur, 'rb') as f_ur:
                    bilingual_bytes = f_en.read() + f_ur.read()
                
                with open(LOADING_AUDIO_PATH, 'wb') as f_out:
                    f_out.write(bilingual_bytes)
                
                if os.path.exists(path_en): os.remove(path_en)
                if os.path.exists(path_ur): os.remove(path_ur)
        except Exception as e:
            print(f"Error merging bilingual loading audio: {e}")

pregenerate_loading_audio()

def get_loading_audio_html():
    if os.path.exists(LOADING_AUDIO_PATH):
        try:
            with open(LOADING_AUDIO_PATH, "rb") as f:
                b64 = base64.b64encode(f.read()).decode("utf-8")
            return f'<audio src="data:audio/mp3;base64,{b64}" autoplay loop style="display:none;"></audio>'
        except Exception as e:
            print(f"Error encoding loading audio: {e}")
    return ''

def create_tts_audio(text, lang='en'):
    if not text or not text.strip():
        return None
    
    selected_voice = VOICE_UR if lang == 'ur' else VOICE_EN
    filepath = os.path.join(REPORTS_DIR, f"tts_{lang}_{uuid.uuid4().hex[:8]}.mp3")
    
    return generate_speech(text.strip(), selected_voice, filepath)

def build_wavesurfer_player_html(audio_file_path, player_id, label_text, is_rtl=False):
    if not audio_file_path or not os.path.exists(audio_file_path):
        return ""
    
    try:
        with open(audio_file_path, "rb") as f:
            b64_data = base64.b64encode(f.read()).decode("utf-8")
    except Exception as e:
        print(f"Error reading audio file: {e}")
        return ""

    direction_style = "direction: rtl; text-align: right;" if is_rtl else "direction: ltr; text-align: left;"
    align_style = "flex-direction: row-reverse;" if is_rtl else "flex-direction: row;"
    
    html = f'''
    <div style="background: #141c16; border: 1px solid #2e4032; border-radius: 8px; padding: 10px 12px; margin-top: 12px; box-shadow: inset 0 1px 3px rgba(0,0,0,0.3); {direction_style}">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
            <span style="font-size: 0.8rem; color: #81c784; font-weight: 600;">{label_text}</span>
            <span id="time-{player_id}" style="font-size: 0.75rem; color: #a0b0a3; font-family: monospace; white-space: nowrap; background: #0c100d; padding: 2px 6px; border-radius: 4px; border: 1px solid #223025;">00:00 / 00:00</span>
        </div>
        
        <audio id="audio-{player_id}" src="data:audio/mp3;base64,{b64_data}" preload="metadata" style="display:none;"
            ontimeupdate="(function(a){{
                var t = document.getElementById('time-{player_id}');
                var p = document.getElementById('progress-{player_id}');
                function fmt(s){{ if(isNaN(s)||!isFinite(s)) return '00:00'; var m=Math.floor(s/60), sec=Math.floor(s%60); return (m<10?'0'+m:m)+':'+(sec<10?'0'+sec:sec); }}
                if(t && a.duration) t.innerText = fmt(a.currentTime) + ' / ' + fmt(a.duration);
                if(p && a.duration) p.style.width = ((a.currentTime / a.duration) * 100) + '%';
            }})(this)"
            onloadedmetadata="(function(a){{
                var t = document.getElementById('time-{player_id}');
                function fmt(s){{ if(isNaN(s)||!isFinite(s)) return '00:00'; var m=Math.floor(s/60), sec=Math.floor(s%60); return (m<10?'0'+m:m)+':'+(sec<10?'0'+sec:sec); }}
                if(t && a.duration) t.innerText = '00:00 / ' + fmt(a.duration);
            }})(this)"
            onplay="(function(){{
                var p = document.getElementById('icon-play-{player_id}');
                var pa = document.getElementById('icon-pause-{player_id}');
                if(p) p.style.display='none';
                if(pa) pa.style.display='block';
            }})()"
            onpause="(function(){{
                var p = document.getElementById('icon-play-{player_id}');
                var pa = document.getElementById('icon-pause-{player_id}');
                if(p) p.style.display='block';
                if(pa) pa.style.display='none';
            }})()"
            onended="(function(a){{
                var p = document.getElementById('icon-play-{player_id}');
                var pa = document.getElementById('icon-pause-{player_id}');
                var pr = document.getElementById('progress-{player_id}');
                var t = document.getElementById('time-{player_id}');
                function fmt(s){{ if(isNaN(s)||!isFinite(s)) return '00:00'; var m=Math.floor(s/60), sec=Math.floor(s%60); return (m<10?'0'+m:m)+':'+(sec<10?'0'+sec:sec); }}
                if(p) p.style.display='block';
                if(pa) pa.style.display='none';
                if(pr) pr.style.width='0%';
                if(t && a.duration) t.innerText = '00:00 / ' + fmt(a.duration);
                a.currentTime = 0;
            }})(this)"
        ></audio>
        
        <div style="display: flex; align-items: center; gap: 10px; {align_style}">
            <button type="button" onclick="(function(){{ var a=document.getElementById('audio-{player_id}'); if(!a)return; if(a.paused){{ document.querySelectorAll('audio').forEach(function(el){{ if(el!==a&&!el.paused)el.pause(); }}); a.play(); }}else{{ a.pause(); }} }})()" id="btn-play-{player_id}" style="background: #2e7d32; color: #ffffff; border: none; width: 34px; height: 34px; border-radius: 50%; cursor: pointer; display: flex; align-items: center; justify-content: center; flex-shrink: 0; padding: 0;" title="Play / Pause">
                <svg id="icon-play-{player_id}" width="14" height="14" viewBox="0 0 24 24" fill="#ffffff" style="display:block;"><path d="M8 5v14l11-7z"/></svg>
                <svg id="icon-pause-{player_id}" width="14" height="14" viewBox="0 0 24 24" fill="#ffffff" style="display:none;"><path d="M6 19h4V5H6v14zm8-14v14h4V5h-4z"/></svg>
            </button>

            <div style="flex-grow: 1; display: flex; align-items: center; cursor: pointer; padding: 4px 0;" onclick="(function(e){{ var a=document.getElementById('audio-{player_id}'); var track=e.currentTarget; if(!a||!track)return; var rect=track.getBoundingClientRect(); var pos=(e.clientX-rect.left)/rect.width; if(a.duration) a.currentTime=pos*a.duration; }})(event)">
                <div style="width: 100%; height: 6px; background: #223025; border-radius: 3px; position: relative; overflow: hidden;">
                    <div id="progress-{player_id}" style="width: 0%; height: 100%; background: linear-gradient(90deg, #388e3c, #81c784); border-radius: 3px;"></div>
                </div>
            </div>

            <button type="button" onclick="(function(){{ var a=document.getElementById('audio-{player_id}'); if(!a)return; a.pause(); a.currentTime=0; var pr=document.getElementById('progress-{player_id}'); if(pr)pr.style.width='0%'; }})()" style="background: #253327; color: #a0b0a3; border: 1px solid #384d3b; width: 28px; height: 28px; border-radius: 50%; cursor: pointer; display: flex; align-items: center; justify-content: center; flex-shrink: 0; padding: 0;" title="Stop">
                <svg width="10" height="10" viewBox="0 0 24 24" fill="#a0b0a3"><path d="M6 6h12v12H6z"/></svg>
            </button>
        </div>
    </div>
    '''
    return html

def log_diagnosis(crop_choice, result):
    try:
        entry = {
            'timestamp': datetime.now(PKT).isoformat(),
            'crop_choice': crop_choice,
            'result': result,
        }
        with open(LOG_PATH, 'a', encoding='utf-8') as f:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')
    except Exception:
        pass

# ---------------------------------------------------------------------------
# Lazy Reference Parsing
# ---------------------------------------------------------------------------
def extract_pdf_text(pdf_path):
    all_text = []
    if not os.path.isfile(pdf_path):
        return ""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages, start=1):
                text = page.extract_text()
                if text:
                    all_text.append(f'--- Page {page_num} ---\n{text}')
    except Exception as e:
        print(f"PDF Parsing Warning ({pdf_path}): {e}")
        return ""
    return '\n\n'.join(all_text)

def load_reference_text(path):
    if not os.path.isfile(path):
        return ""
    if path.lower().endswith('.txt'):
        with open(path, 'r', encoding='utf-8') as f:
            return f.read()
    return extract_pdf_text(path)

@functools.lru_cache(maxsize=None)
def get_crop_reference(crop_name: str) -> str:
    # Cached after first use per crop -- avoids re-parsing the same PDF
    # with pdfplumber on every single diagnosis request.
    path = PDF_CROPS.get(crop_name)
    if path and os.path.isfile(path):
        return load_reference_text(path)
    return ""

# ---------------------------------------------------------------------------
# System Prompt & Diagnosis Logic
# ---------------------------------------------------------------------------
SYSTEM_PROMPT_TEMPLATE = '''You are an expert plant pathologist examining a photo submitted as a <<CROP_NAME>> crop photo.

STEP 1 — Crop Identity Check:
Determine whether the photo plausibly shows a <<CROP_NAME>> plant. Only flag a mismatch if reasonably confident.

STEP 2 — Field Diagnostic & Analysis (ONLY if Step 1 found no mismatch):
Examine the image carefully for visible disease symptoms using strictly verified facts from the reference document below.

CRITICAL URDU TERMINOLOGY INSTRUCTIONS:
- STRICTLY FORBIDDEN: Do NOT use phonetic English transliteration in any Urdu fields (e.g., NEVER write "لیف اسکیالڈ" for Leaf Scald, "بلاسٹ" for Blast, "کینکر" for Canker, or "مائکروڈوچیم" for Microdochium).
- ALWAYS use authentic, native agricultural Urdu terms used by Pakistani farmers and local agricultural departments.
  Examples of proper terminology:
  * Leaf Scald -> چاول کے پتے کا جھلساؤ / پتے کا سڑن
  * Rice Blast -> چاول کا بلاسٹ / دھان کا جھلساؤ
  * Brown Spot -> بھورے دھبے
  * Bacterial Leaf Blight -> بیکٹیریائی پتے کا جھلساؤ
  * Sheath Blight -> غلاف کا جھلساؤ
  * Smut -> کنگری / کاجلیا
  * Rust -> رتاوا / رتوآ
  * Powdery Mildew -> سفید فپھوندی
- Write symptoms, root causes, and practical remedies in fluent, natural agricultural Urdu using local measurements and farming vocabulary.

OUTPUT INSTRUCTIONS FOR DIAGNOSIS:
1. Crop Name: State the standard crop name in English and authentic Urdu script.
2. Disease Name: Identify the exact plant disease in English and its standard native agricultural Urdu name.
3. Symptoms: Provide a clear, detailed description of observable field symptoms in English and natural Urdu.
4. Diagnosis: Explain the underlying cause and likely prognosis of the disease (why it happens, how it spreads, what happens if untreated) in English and natural Urdu. Do NOT include treatment steps here.
5. Management: Provide clear, practical, step-by-step field management and treatment guidance (e.g. recommended fungicide/pesticide class, cultural practices, prevention for future seasons, local measurements/dosage where relevant) that a Pakistani farmer can act on immediately, in English and natural agricultural Urdu.
6. Source Reference: State the reference PDF document path or name used to verify symptoms and remedies (used internally for records; not shown to the farmer).

REFERENCE DOCUMENT:
<<REFERENCE_TEXT>>
'''

class DiagnosisSchema(BaseModel):
    image_matches_selected_crop: bool
    likely_actual_crop_en: str
    likely_actual_crop_ur: str
    has_disease: bool
    disease_name_en: str
    disease_name_ur: str
    crop_name_ur: str
    symptoms_en: str
    symptoms_ur: str
    diagnosis_en: str
    diagnosis_ur: str
    management_en: str
    management_ur: str
    source_ref: str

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

def generate_with_retry(max_retries=3, **kwargs):
    delay = 2
    for attempt in range(max_retries + 1):
        try:
            return client.models.generate_content(**kwargs)
        except ClientError as e:
            code = getattr(e, 'code', None)
            err_str = str(e)
            if (code in (429, 503) or '429' in err_str or '503' in err_str or 'UNAVAILABLE' in err_str) and attempt < max_retries:
                time.sleep(delay)
                delay *= 2
                continue
            raise

def resize_for_api(pil_image, max_dim=1024):
    if pil_image is None:
        return pil_image
    if max(pil_image.size) > max_dim:
        pil_image = pil_image.copy()
        pil_image.thumbnail((max_dim, max_dim))
    return pil_image

def diagnose_crop_image(pil_image, crop_name):
    pil_image = resize_for_api(pil_image)
    ref_text = get_crop_reference(crop_name)
    system_prompt = build_system_prompt(crop_name, ref_text)
    
    response = generate_with_retry(
        model=MODEL,
        contents=[f'Examine this {crop_name.lower()} photo and return the JSON described.', pil_image],
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            max_output_tokens=1000,
            response_mime_type='application/json',
            response_schema=DiagnosisSchema,
            thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.MINIMAL),
        ),
    )
    result = parse_json_response(response.text)
    if 'error' not in result:
        result['detected_crop'] = crop_name
        if not result.get('source_ref'):
            result['source_ref'] = PDF_CROPS.get(crop_name, 'N/A')
    return result

# ---------------------------------------------------------------------------
# UI Helpers & Formatting
# ---------------------------------------------------------------------------
CROP_NAME_UR = {
    'Bajra': 'باجرہ',
    'Barley': 'جؤ',
    'Chili': 'مرچ',
    'Coriander': 'دھنیا',
    'Cotton': 'کپاس',
    'Gram': 'چنا',
    'Groundnut': 'مونگ پھلی',
    'Jowar': 'جوار',
    'Maize': 'مکئی',
    'Mustard': 'سرسوں',
    'Oilseed': 'روغنی بیج',
    'Onion': 'پیاز',
    'Potato': 'آلو',
    'Rice': 'چاول',
    'Safflower': 'کسم',
    'Sesamum': 'تل',
    'Soybean': 'سویابین',
    'Sugarcane': 'گنا',
    'Sunflower': 'سورج مکھی',
    'Tobacco': 'تمباکو',
    'Tomato': 'ٹماٹر',
    'Turmeric': 'ہلدی',
    'Wheat': 'گندم',
}

OPT_ALL = "ALL CROPS"
OPT_KHARIF = "KHARIF CROPS"
OPT_RABI = "RABI CROPS"
SEASON_CHOICES = [OPT_ALL, OPT_KHARIF, OPT_RABI]

def build_crop_choices(selected_season=OPT_ALL):
    if selected_season == OPT_RABI:
        filtered = [c for c in ALL_CROPS if CROP_SEASON.get(c) == 'Rabi']
    elif selected_season == OPT_KHARIF:
        filtered = [c for c in ALL_CROPS if CROP_SEASON.get(c) == 'Kharif']
    else:
        filtered = ALL_CROPS

    return sorted(filtered)

CROP_CHOICES = build_crop_choices(OPT_ALL)

CUSTOM_CSS = '''
@import url('https://fonts.googleapis.com/css2?family=Noto+Nastaliq+Urdu:wght@400;700&family=Libre+Baskerville:ital,wght@0,400;0,700;1,400&display=swap');

html, body {
    overflow-y: auto !important;
    height: auto !important;
    min-height: 100% !important;
    background-color: #0f1411 !important;
    color: #f0f5f1 !important;
}

*, html, body, .gradio-container, .gradio-container * {
    font-family: 'Libre Baskerville', 'Noto Nastaliq Urdu', Georgia, serif !important;
    box-sizing: border-box !important;
}

.gradio-container {
    max-width: 1280px !important;
    margin: 0 auto !important;
    background-color: #0f1411 !important;
    padding-bottom: 40px !important;
}

.step1-title {
    font-size: 1.05rem !important;
    font-weight: 700 !important;
    color: #81c784 !important;
    margin-bottom: 10px !important;
    text-transform: uppercase !important;
    letter-spacing: 0.5px !important;
}

#step1-container {
    max-width: 850px;
    margin: 0 auto 20px auto;
    background: #18221b;
    border: 1px solid #2e4032;
    border-radius: 0px;
    padding: 16px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.3);
}

#season-tabs {
    background: #111712 !important;
    border: 1px solid #28382b !important;
    border-radius: 0px !important;
    padding: 3px !important;
    margin-bottom: 8px !important;
}

#season-tabs .aria-widget, #season-tabs .options, #season-tabs fieldset, #season-tabs div {
    display: flex !important;
    flex-direction: row !important;
    gap: 4px !important;
    border: none !important;
    background: transparent !important;
    padding: 0 !important;
    margin: 0 !important;
}

#season-tabs label {
    flex: 1 1 0 !important;
    text-align: center !important;
    justify-content: center !important;
    padding: 8px 12px !important;
    border-radius: 0px !important;
    background: transparent !important;
    color: #a0b0a3 !important;
    font-weight: 700 !important;
    font-size: 0.85rem !important;
    cursor: pointer !important;
    transition: all 0.2s ease !important;
    border: none !important;
    margin: 0 !important;
}

#season-tabs input[type="radio"] {
    display: none !important;
}

#season-tabs label:has(input:checked), #season-tabs label.selected {
    background: #2e7d32 !important;
    color: #ffffff !important;
    box-shadow: 0 2px 6px rgba(0,0,0,0.4) !important;
}

#crop-pills {
    background: #111712 !important;
    border: 1px solid #28382b !important;
    border-radius: 0px !important;
    padding: 8px 10px !important;
}

#crop-pills .options, #crop-pills fieldset, #crop-pills div {
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    overflow-x: auto !important;
    gap: 8px !important;
    padding-bottom: 6px !important;
    scrollbar-width: thin !important;
    scrollbar-color: #388e3c #1b261f !important;
}

#crop-pills .options::-webkit-scrollbar, #crop-pills div::-webkit-scrollbar {
    height: 6px !important;
}
#crop-pills .options::-webkit-scrollbar-track, #crop-pills div::-webkit-scrollbar-track {
    background: #1b261f !important;
    border-radius: 0px !important;
}
#crop-pills .options::-webkit-scrollbar-thumb, #crop-pills div::-webkit-scrollbar-thumb {
    background: #388e3c !important;
    border-radius: 0px !important;
}

#crop-pills label {
    flex: 0 0 auto !important;
    white-space: nowrap !important;
    padding: 6px 16px !important;
    background: #1b261f !important;
    border: 1px solid #2e4032 !important;
    border-radius: 0px !important;
    color: #e0e0e0 !important;
    font-size: 0.88rem !important;
    font-weight: 600 !important;
    cursor: pointer !important;
    transition: all 0.15s ease !important;
    margin: 0 !important;
}

#crop-pills input[type="radio"] {
    display: none !important;
}

#crop-pills label:has(input:checked), #crop-pills label.selected {
    background: #2e7d32 !important;
    border-color: #81c784 !important;
    color: #ffffff !important;
    box-shadow: 0 0 8px rgba(129, 199, 132, 0.4) !important;
}

.three-col-row { 
    display: flex !important; 
    flex-direction: row !important; 
    flex-wrap: nowrap !important; 
    gap: 16px !important; 
    width: 100% !important; 
    align-items: stretch !important;
}

.three-col-row > div { 
    flex: 1 1 0 !important; 
    min-width: 0 !important; 
}

.result-card { 
    background: #18221b !important; 
    border: 1.5px solid #388e3c !important; 
    border-radius: 0px !important; 
    padding: 20px; 
    min-height: 440px; 
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.4);
    display: flex !important; 
    flex-direction: column !important; 
    justify-content: space-between !important; 
}

.card-content { 
    overflow-y: auto !important; 
    flex-grow: 1 !important; 
    padding-right: 4px; 
    color: #f0f5f1 !important;
    font-size: 1rem !important;
}

.card-content p, .card-content span, .card-content b {
    color: #ffffff !important;
}

.urdu-block { 
    direction: rtl !important; 
    text-align: right !important; 
    font-family: 'Noto Nastaliq Urdu', serif !important; 
    line-height: 2.3 !important; 
    color: #ffffff !important; 
}

.en-block { 
    direction: ltr !important; 
    text-align: left !important; 
    font-family: 'Libre Baskerville', Georgia, serif !important; 
    line-height: 1.8 !important; 
    color: #ffffff !important; 
}

.card-header-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1px solid #2e4032;
    padding-bottom: 10px;
    margin-bottom: 14px;
}

.card-header-row h3 {
    margin: 0 !important;
    color: #a5d6a7 !important;
    font-weight: 700 !important;
    border: none !important;
    padding: 0 !important;
}

#crop-image-box { 
    background: #141c16 !important; 
    border: 2px dashed #4caf50 !important; 
    border-radius: 0px !important; 
    min-height: 440px !important; 
}

#crop-image-box * {
    background: transparent !important;
}

#crop-image-box button,
#crop-image-box span,
#crop-image-box p,
#crop-image-box svg {
    color: #81c784 !important;
    fill: #81c784 !important;
}

.action-row { display: flex !important; gap: 14px !important; margin-top: 20px !important; }
.action-row button, .action-row a { flex: 1 1 0 !important; height: 50px !important; font-size: 1.05rem !important; font-weight: 600 !important; border-radius: 0px !important; cursor: pointer !important; }
.btn-submit { background: linear-gradient(135deg, #2e7d32, #1b5e20) !important; color: #ffffff !important; border: none !important; }
.btn-neutral { background: #253327 !important; color: #ffffff !important; border: 1px solid #384d3b !important; }

.card-loader-container { display: flex; flex-direction: column; align-items: center; justify-content: center; min-height: 200px; }
.loader-wrapper { position: relative; display: flex; align-items: center; justify-content: center; width: 120px; height: 120px; border-radius: 50%; }
.loader-circle { position: absolute; top: 0; left: 0; width: 100%; aspect-ratio: 1 / 1; border-radius: 50%; animation: loader-combined 2.3s linear infinite; }
@keyframes loader-combined {
    0% { transform: rotate(90deg); box-shadow: 0 6px 12px 0 #81c784 inset; }
    50% { transform: rotate(270deg); box-shadow: 0 6px 12px 0 #66bb6a inset; }
    100% { transform: rotate(450deg); box-shadow: 0 6px 12px 0 #81c784 inset; }
}
'''
def urdu_block(inner_html):
    return f'<div class="result-card urdu-block">{inner_html}</div>'

def english_block(inner_html):
    return f'<div class="result-card en-block">{inner_html}</div>'

def get_loader_html_en():
    audio_html = get_loading_audio_html()
    inner = f'''
    {audio_html}
    <div class="card-header-row">
        <h3>Analyzing Image...</h3>
    </div>
    <div class="card-loader-container">
      <div class="loader-wrapper">
        <span style="color:#ffffff; font-size: 0.9rem;">Analyzing...</span>
        <div class="loader-circle"></div>
      </div>
    </div>
    '''
    return english_block(inner)

def get_loader_html_ur():
    inner = '''
    <div class="card-header-row">
        <h3><b>تجزیہ ہو رہا ہے...</b></h3>
    </div>
    <div class="card-loader-container">
      <div class="loader-wrapper">
        <span style="color:#ffffff; font-size: 0.95rem;">تجزیہ جاری ہے...</span>
        <div class="loader-circle"></div>
      </div>
    </div>
    '''
    return urdu_block(inner)

def format_initial_state():
    en = english_block('''
    <div class="card-header-row">
        <h3>Diagnosis Result</h3>
    </div>
    <div class="card-content">Upload a crop photo in Step 2 and click <b>Submit</b> to analyze disease.</div>
    ''')
    ur = urdu_block('''
    <div class="card-header-row">
        <h3><b>تشخیص کا نتیجہ</b></h3>
    </div>
    <div class="card-content">مرحلہ 2 میں تصویر اپلوڈ کریں اور بیماری کی تشخیص کے لیے <b>تجزیہ کریں</b> پر کلک کریں۔</div>
    ''')
    return en, ur

def format_mismatch(crop_name, crop_name_ur, likely_en, likely_ur, en_audio="", ur_audio=""):
    en_html = english_block(f'''
    <div>
        <div class="card-header-row">
            <h3 style="color: #e57373 !important;">Mismatch Detected</h3>
        </div>
        <div class="card-content">
            <p><b>Crop:</b> <b>{crop_name}</b></p>
            <p>Photo does not match <b>{crop_name}</b>. It appears to show <b>{likely_en or "a different crop"}</b>.</p>
        </div>
    </div>
    {en_audio}
    ''')
    
    ur_html = urdu_block(f'''
    <div>
        <div class="card-header-row">
            <h3 style="color: #e57373 !important;"><b>غیر متعلقہ تصویر</b></h3>
        </div>
        <div class="card-content">
            <p><b>فصل:</b> <b>{crop_name_ur}</b></p>
            <p>یہ تصویر <b>{crop_name_ur}</b> کی معلوم نہیں ہوتی۔ یہ <b>{likely_ur or likely_en or "کسی اور فصل"}</b> کی معلوم ہوتی ہے۔</p>
        </div>
    </div>
    {ur_audio}
    ''')
    
    en_text = f"Mismatch detected. Selected crop is {crop_name}. However, the uploaded photo does not match {crop_name}. It appears to show {likely_en or 'a different crop'}."
    ur_text = f"غیر متعلقہ تصویر۔ منتخب کردہ فصل {crop_name_ur} ہے۔ یہ تصویر {crop_name_ur} کی معلوم نہیں ہوتی۔"
    
    return en_html, ur_html, en_text, ur_text

def format_healthy(crop_name, crop_name_ur, en_audio="", ur_audio=""):
    en_html = english_block(f'''
    <div>
        <div class="card-header-row">
            <h3>Healthy Crop</h3>
        </div>
        <div class="card-content">
            <p><b>Crop:</b> <b>{crop_name}</b></p>
            <p><b style="color: #66bb6a;">Disease: None (Healthy)</b></p>
            <p>The uploaded photo shows no visible signs of disease or infection.</p>
        </div>
    </div>
    {en_audio}
    ''')
    
    ur_html = urdu_block(f'''
    <div>
        <div class="card-header-row">
            <h3><b>صحت مند فصل</b></h3>
        </div>
        <div class="card-content">
            <p><b>فصل:</b> <b>{crop_name_ur}</b></p>
            <p><b style="color: #66bb6a;">بیماری: کوئی نہیں (صحت مند)</b></p>
            <p>اپلوڈ کی گئی تصویر میں بیماری کی کوئی علامات ظاہر نہیں ہوئی ہیں۔</p>
        </div>
    </div>
    {ur_audio}
    ''')
    
    en_text = f"Healthy Crop. Crop: {crop_name}. The uploaded photo shows no visible signs of disease or infection."
    ur_text = f"صحت مند فصل۔ فصل: {crop_name_ur}۔ اپلوڈ کی گئی تصویر میں بیماری کی کوئی علامات ظاہر نہیں ہوئی ہیں۔"
    
    return en_html, ur_html, en_text, ur_text

def format_disease(result, crop_name, crop_name_ur, en_audio="", ur_audio=""):
    disease_en = result.get('disease_name_en', 'Unknown')
    disease_ur = result.get('disease_name_ur', 'نامعلوم')
    symptoms_en = result.get('symptoms_en', '')
    symptoms_ur = result.get('symptoms_ur', '')
    diagnosis_en = result.get('diagnosis_en', '')
    diagnosis_ur = result.get('diagnosis_ur', '')
    management_en = result.get('management_en', '')
    management_ur = result.get('management_ur', '')

    en_html = english_block(f'''
    <div>
        <div class="card-header-row">
            <h3>Diagnostic Output</h3>
        </div>
        <div class="card-content">
            <p style="margin-bottom: 6px;"><b>Crop:</b> <b>{crop_name}</b></p>
            <p style="margin-bottom: 12px;"><b>Disease:</b> <b style="color: #ffb74d;">{disease_en}</b></p>
            <p style="margin-bottom: 10px;"><b>Symptoms:</b> {symptoms_en}</p>
            <p style="margin-bottom: 10px;"><b>Diagnosis:</b> {diagnosis_en}</p>
            <p style="margin-bottom: 10px;"><b>Management:</b> {management_en}</p>
        </div>
    </div>
    {en_audio}
    ''')
    
    ur_html = urdu_block(f'''
    <div>
        <div class="card-header-row">
            <h3><b>تشخیصی آؤٹ پٹ</b></h3>
        </div>
        <div class="card-content">
            <p style="margin-bottom: 6px;"><b>فصل:</b> <b>{crop_name_ur}</b></p>
            <p style="margin-bottom: 12px;"><b>بیماری:</b> <b style="color: #ffb74d;">{disease_ur}</b></p>
            <br>
            <p style="margin-top: 10px; margin-bottom: 14px;"><b>علامات:</b> {symptoms_ur}</p>
            <br>
            <p style="margin-bottom: 10px;"><b>تشخیص:</b> {diagnosis_ur}</p>
            <br>
            <p style="margin-bottom: 10px;"><b>انتظام و علاج:</b> {management_ur}</p>
        </div>
    </div>
    {ur_audio}
    ''')

    en_text = f"Crop: {crop_name}. Disease: {disease_en}. Symptoms: {symptoms_en}. Real-life Diagnosis: {diagnosis_en}. Management: {management_en}"
    ur_text = f"فصل: {crop_name_ur}۔ بیماری: {disease_ur}۔ علامات: {symptoms_ur}۔ تشخیص: {diagnosis_ur}۔ انتظام و علاج: {management_ur}"

    return en_html, ur_html, en_text, ur_text

# ---------------------------------------------------------------------------
# PDF Report Generation
# ---------------------------------------------------------------------------
def format_urdu_pdf_text(text: str) -> str:
    # IMPORTANT: do NOT reshape/bidi-reorder here. NotoNastaliqUrdu (like most
    # modern Nastaliq/OpenType Arabic fonts) has no glyphs at all for the
    # legacy Arabic "Presentation Forms" codepoints that arabic_reshaper
    # produces -- that is why Urdu text was rendering blank/garbled even
    # after fixing the font selection. fpdf2's own text-shaping engine
    # (enabled via pdf.set_text_shaping(True), see build_pdf_report) performs
    # the real contextual joining + right-to-left ordering itself, and it
    # expects the original, un-reshaped, logical-order text.
    return text or ""

class ProfessionalPDFReport(FPDF):
    def header(self):
        self.set_draw_color(46, 64, 50)
        self.set_line_width(0.8)
        self.rect(8, 8, 194, 281)
        self.set_line_width(0.2)
        self.rect(9.5, 9.5, 191, 278)

    def footer(self):
        self.set_y(-18)
        self.set_font('Helvetica', 'I', 8)
        self.set_text_color(120, 120, 120)
        self.cell(
            0,
            10,
            f'Page {self.page_no()}  |  AI Crop Health Diagnostic System Report',
            align='C',
        )

def build_pdf_report(result, pil_image, crop_name, crop_name_ur):
    pdf = ProfessionalPDFReport(format='A4')
    pdf.set_margins(14, 14, 14)
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()

    en_font = 'Helvetica'
    if os.path.isfile(BASKERVILLE_REGULAR_PATH):
        try:
            pdf.add_font('Baskerville', '', BASKERVILLE_REGULAR_PATH)
            pdf.add_font(
                'Baskerville',
                'B',
                BASKERVILLE_BOLD_PATH
                if os.path.isfile(BASKERVILLE_BOLD_PATH)
                else BASKERVILLE_REGULAR_PATH,
            )
            en_font = 'Baskerville'
        except Exception:
            en_font = 'Helvetica'

    has_urdu_font = False
    if os.path.isfile(URDU_FONT_PATH):
        try:
            pdf.add_font('UrduFont', '', URDU_FONT_PATH)
            # Real OpenType shaping (HarfBuzz, via the "uharfbuzz" pip
            # package) is required for Nastaliq's contextual letterforms and
            # correct right-to-left ordering -- without this, Urdu renders
            # blank regardless of which font is selected. has_urdu_font is
            # only set once this succeeds, so a missing uharfbuzz install
            # falls back to skipping the Urdu section instead of silently
            # printing blank/broken text again.
            pdf.set_text_shaping(True)
            has_urdu_font = True
        except Exception as e:
            print(f'Urdu Font Load Error: {e}')

    gen_time = datetime.now(PKT).strftime('%B %d, %Y - %I:%M %p PKT')
    disease_en = result.get(
        'disease_name_en',
        'Healthy' if not result.get('has_disease') else 'Unknown',
    )
    disease_ur = result.get(
        'disease_name_ur',
        'صحت مند' if not result.get('has_disease') else 'نامعلوم',
    )

    pdf.set_fill_color(27, 36, 30)
    pdf.rect(12, 12, 186, 22, 'F')

    pdf.set_xy(12, 15)
    pdf.set_text_color(129, 199, 132)
    pdf.set_font(en_font, 'B', 15)
    pdf.cell(186, 7, 'CROP HEALTH DIAGNOSTIC REPORT', ln=True, align='C')

    pdf.set_font(en_font, '', 8.5)
    pdf.set_text_color(180, 200, 185)
    pdf.cell(186, 5, f'Generated On: {gen_time}', ln=True, align='C')
    pdf.ln(8)

    start_y = pdf.get_y()

    if pil_image:
        temp_img_path = os.path.join(
            REPORTS_DIR, f'temp_{uuid.uuid4().hex}.jpg'
        )
        pil_image.save(temp_img_path)

        img_x, img_y, img_w, img_h = 14, start_y, 58, 58

        pdf.set_fill_color(240, 244, 241)
        pdf.set_draw_color(46, 64, 50)
        pdf.set_line_width(0.4)
        pdf.rect(img_x - 1, img_y - 1, img_w + 2, img_h + 2, 'DF')

        pdf.image(temp_img_path, x=img_x, y=img_y, w=img_w, h=img_h)

        try:
            os.remove(temp_img_path)
        except Exception:
            pass

        text_x = 78
    else:
        text_x = 14

    pdf.set_xy(text_x, start_y)
    pdf.set_text_color(46, 77, 52)
    pdf.set_font(en_font, 'B', 11)
    pdf.cell(0, 6, 'SUMMARY METADATA', ln=True)
    pdf.set_draw_color(46, 77, 52)
    pdf.set_line_width(0.3)
    pdf.line(text_x, pdf.get_y(), 196, pdf.get_y())
    pdf.ln(3)

    pdf.set_text_color(30, 30, 30)

    # Crop Name row -- English label/value use en_font, Urdu name uses
    # UrduFont so the Urdu glyphs actually render instead of coming out
    # blank (the previous version drew the whole line in en_font, which
    # has no Urdu glyphs).
    pdf.set_x(text_x)
    pdf.set_font(en_font, 'B', 9.5)
    pdf.write(6, 'Crop Name: ')
    pdf.set_font(en_font, '', 9.5)
    pdf.write(6, f'{crop_name} (')
    if has_urdu_font:
        pdf.set_font('UrduFont', '', 10.5)
        pdf.write(6, format_urdu_pdf_text(crop_name_ur))
    else:
        pdf.set_font(en_font, '', 9.5)
        pdf.write(6, crop_name_ur)
    pdf.set_font(en_font, '', 9.5)
    pdf.write(6, ')')
    pdf.ln(6)

    # Disease row -- bold + a brighter red (green when healthy) for BOTH
    # languages, with the Urdu portion rendered in UrduFont so it's visible.
    pdf.set_text_color(30, 30, 30)
    pdf.set_x(text_x)
    pdf.set_font(en_font, 'B', 9.5)
    pdf.write(6, 'Disease: ')
    if result.get('has_disease'):
        pdf.set_text_color(200, 0, 0)
    else:
        pdf.set_text_color(27, 94, 32)
    pdf.set_font(en_font, 'B', 9.5)
    pdf.write(6, f'{disease_en} / ')
    if has_urdu_font:
        pdf.set_font('UrduFont', '', 11)
        pdf.write(6, format_urdu_pdf_text(disease_ur))
    else:
        pdf.set_font(en_font, 'B', 9.5)
        pdf.write(6, disease_ur)
    pdf.ln(6)

    # Status row -- same mixed-font fix as Crop Name.
    pdf.set_text_color(30, 30, 30)
    pdf.set_x(text_x)
    pdf.set_font(en_font, 'B', 9.5)
    pdf.write(6, 'Status: ')
    if result.get('has_disease'):
        status_en, status_ur = 'Infected', 'متاثرہ'
    elif not result.get('image_matches_selected_crop'):
        status_en, status_ur = 'Mismatch', 'غیر متعلقہ'
    else:
        status_en, status_ur = 'Healthy', 'صحت مند'
    pdf.set_font(en_font, '', 9.5)
    pdf.write(6, f'{status_en} / ')
    if has_urdu_font:
        pdf.set_font('UrduFont', '', 10.5)
        pdf.write(6, format_urdu_pdf_text(status_ur))
    else:
        pdf.set_font(en_font, '', 9.5)
        pdf.write(6, status_ur)
    pdf.ln(6)
    # Source Doc row removed per request.

    pdf.set_xy(14, max(pdf.get_y(), start_y + 63))

    pdf.set_draw_color(210, 220, 212)
    pdf.set_line_width(0.2)
    pdf.line(14, pdf.get_y(), 196, pdf.get_y())
    pdf.ln(5)

    pdf.set_text_color(30, 80, 40)
    pdf.set_font(en_font, 'B', 11)
    pdf.cell(0, 6, 'ENGLISH DIAGNOSTIC DETAILS', ln=True)
    pdf.set_draw_color(30, 80, 40)
    pdf.set_line_width(0.3)
    pdf.line(14, pdf.get_y(), 85, pdf.get_y())
    pdf.ln(4)

    def en_subheading(label):
        pdf.set_text_color(40, 40, 40)
        pdf.set_font(en_font, 'B', 9.5)
        pdf.cell(0, 5, label, ln=True)
        underline_w = pdf.get_string_width(label) + 1
        pdf.set_draw_color(150, 165, 152)
        pdf.set_line_width(0.2)
        pdf.line(14, pdf.get_y(), 14 + underline_w, pdf.get_y())
        pdf.ln(2)

    en_subheading('Symptoms:')
    pdf.set_font(en_font, '', 9)
    pdf.multi_cell(182, 5, result.get('symptoms_en', 'N/A'))
    pdf.ln(3)

    en_subheading('Diagnosis:')
    pdf.set_font(en_font, '', 9)
    pdf.multi_cell(182, 5, result.get('diagnosis_en', 'N/A'))
    pdf.ln(3)

    en_subheading('Management:')
    pdf.set_font(en_font, '', 9)
    pdf.multi_cell(182, 5, result.get('management_en', 'N/A'))
    pdf.ln(5)

    pdf.set_draw_color(210, 220, 212)
    pdf.set_line_width(0.2)
    pdf.line(14, pdf.get_y(), 196, pdf.get_y())
    pdf.ln(5)

    if has_urdu_font:
        pdf.set_text_color(30, 80, 40)
        pdf.set_font('UrduFont', '', 13)
        pdf.cell(
            0,
            7,
            format_urdu_pdf_text('اردو تشخیصی تفصیلات'),
            ln=True,
            align='R',
        )
        pdf.set_draw_color(30, 80, 40)
        pdf.set_line_width(0.3)
        pdf.line(125, pdf.get_y(), 196, pdf.get_y())
        pdf.ln(4)

        def ur_subheading(label):
            pdf.set_text_color(30, 80, 40)
            pdf.set_font('UrduFont', '', 11.5)
            txt = format_urdu_pdf_text(label)
            pdf.cell(0, 6, txt, ln=True, align='R')
            underline_w = pdf.get_string_width(txt) + 2
            pdf.set_draw_color(150, 165, 152)
            pdf.set_line_width(0.2)
            pdf.line(196 - underline_w, pdf.get_y(), 196, pdf.get_y())
            pdf.ln(2)
            pdf.set_text_color(40, 40, 40)
            pdf.set_font('UrduFont', '', 10.5)

        ur_subheading('علامات:')
        symptoms_ur_reshaped = format_urdu_pdf_text(
            result.get('symptoms_ur', 'N/A')
        )
        pdf.multi_cell(182, 7, symptoms_ur_reshaped, align='R')
        pdf.ln(3)

        ur_subheading('تشخیص:')
        diagnosis_ur_reshaped = format_urdu_pdf_text(
            result.get('diagnosis_ur', 'N/A')
        )
        pdf.multi_cell(182, 7, diagnosis_ur_reshaped, align='R')
        pdf.ln(3)

        ur_subheading('انتظام و علاج:')
        management_ur_reshaped = format_urdu_pdf_text(
            result.get('management_ur', 'N/A')
        )
        pdf.multi_cell(182, 7, management_ur_reshaped, align='R')

    clean_crop = re.sub(r'[^a-zA-Z0-9]', '_', crop_name).strip('_')
    clean_disease = re.sub(r'[^a-zA-Z0-9]', '_', disease_en).strip('_')
    unique_id = uuid.uuid4().hex[:8]
    pdf_filename = f'{clean_crop}_{clean_disease}_{unique_id}_Report.pdf'
    out_path = os.path.join(REPORTS_DIR, pdf_filename)

    pdf.output(out_path)
    return out_path


# ---------------------------------------------------------------------------
# Core Handler
# ---------------------------------------------------------------------------
def process_diagnosis(pil_image, crop_choice):
    if not crop_choice or pil_image is None:
        msg_en = "Select a crop and upload a photo first."
        msg_ur = "براہ کرم فصل اور تصویر کا انتخاب کریں۔"
        yield (
            english_block(f'<div>{msg_en}</div>'),
            urdu_block(f'<div>{msg_ur}</div>'),
            None,
            gr.update(interactive=False),
            gr.update(value="", visible=False),
            gr.update(value="", visible=False),
            gr.update(interactive=True)
        )
        return

    try:
        # 1. Display loading UI with bilingual looping background audio,
        #    and disable Submit so a slow connection can't fire duplicate requests.
        yield (
            get_loader_html_en(),
            get_loader_html_ur(),
            None,
            gr.update(interactive=False),
            gr.update(value="", visible=False),
            gr.update(value="", visible=False),
            gr.update(interactive=False)
        )

        # 2. Execute diagnosis in background thread
        with concurrent.futures.ThreadPoolExecutor() as executor:
            future = executor.submit(diagnose_crop_image, pil_image, crop_choice)
            while not future.done():
                time.sleep(0.5)

            res = future.result()

        log_diagnosis(crop_choice, res)
        crop_ur = CROP_NAME_UR.get(crop_choice, crop_choice)

        if not res.get('image_matches_selected_crop', True):
            _, _, en_text, ur_text = format_mismatch(crop_choice, crop_ur, res.get('likely_actual_crop_en'), res.get('likely_actual_crop_ur'))
            en_audio_file = create_tts_audio(en_text, lang='en')
            ur_audio_file = create_tts_audio(ur_text, lang='ur')
            en_wave_html = build_wavesurfer_player_html(en_audio_file, "wave-player-en", "Audio Summary (EN)", is_rtl=False)
            ur_wave_html = build_wavesurfer_player_html(ur_audio_file, "wave-player-ur", "صوتی خلاصہ", is_rtl=True)
            en_html, ur_html, _, _ = format_mismatch(crop_choice, crop_ur, res.get('likely_actual_crop_en'), res.get('likely_actual_crop_ur'), en_wave_html, ur_wave_html)

        elif not res.get('has_disease', False):
            _, _, en_text, ur_text = format_healthy(crop_choice, crop_ur)
            en_audio_file = create_tts_audio(en_text, lang='en')
            ur_audio_file = create_tts_audio(ur_text, lang='ur')
            en_wave_html = build_wavesurfer_player_html(en_audio_file, "wave-player-en", "Audio Summary (EN)", is_rtl=False)
            ur_wave_html = build_wavesurfer_player_html(ur_audio_file, "wave-player-ur", "صوتی خلاصہ", is_rtl=True)
            en_html, ur_html, _, _ = format_healthy(crop_choice, crop_ur, en_wave_html, ur_wave_html)

        else:
            _, _, en_text, ur_text = format_disease(res, crop_choice, crop_ur)
            en_audio_file = create_tts_audio(en_text, lang='en')
            ur_audio_file = create_tts_audio(ur_text, lang='ur')
            en_wave_html = build_wavesurfer_player_html(en_audio_file, "wave-player-en", "Audio Summary (EN)", is_rtl=False)
            ur_wave_html = build_wavesurfer_player_html(ur_audio_file, "wave-player-ur", "صوتی خلاصہ", is_rtl=True)
            en_html, ur_html, _, _ = format_disease(res, crop_choice, crop_ur, en_wave_html, ur_wave_html)

        pdf_path = build_pdf_report(res, pil_image, crop_choice, crop_ur)

        # 3. Yield final output (replaces loader HTML and stops loading audio),
        #    and re-enable Submit for the next diagnosis.
        yield (
            en_html,
            ur_html,
            res,
            gr.update(value=pdf_path, interactive=True),
            gr.update(value="", visible=False),
            gr.update(value="", visible=False),
            gr.update(interactive=True)
        )

    except Exception as e:
        yield (
            english_block(f'<div>Error processing image: {str(e)}</div>'),
            urdu_block('<div>تصویر کی پروسیسنگ میں خرابی پیش آئی۔</div>'),
            None,
            gr.update(interactive=False),
            gr.update(value="", visible=False),
            gr.update(value="", visible=False),
            gr.update(interactive=True)
        )

# ---------------------------------------------------------------------------
# UI Helpers & Handlers
# ---------------------------------------------------------------------------
def update_season_filter(selected_season):
    new_choices = build_crop_choices(selected_season)
    return gr.update(choices=new_choices, value=None)

def clear_all():
    en, ur = format_initial_state()
    default_choices = build_crop_choices(OPT_ALL)
    return (
        OPT_ALL,
        gr.update(choices=default_choices, value=None),
        None, en, ur, None,
        gr.update(value=None, interactive=False),
        gr.update(value="", visible=False),
        gr.update(value="", visible=False),
        gr.update(interactive=True)
    )

init_en, init_ur = format_initial_state()

# ---------------------------------------------------------------------------
# Gradio Interface Construction
# ---------------------------------------------------------------------------
with gr.Blocks(css=CUSTOM_CSS, title="Crop Health Diagnoser") as demo:
    state_result = gr.State()

    gr.Markdown(
        "<h1 style='text-align: center; color: #81c784; margin-bottom: 4px; font-size: 2.2rem;'>Crop Health Diagnoser</h1>"
        "<p style='text-align: center; color: #b0bec5; margin-top: 0; font-size: 1rem;'>AI-Powered Bilingual Crop Disease Detection & Advice</p>"
    )

    with gr.Column(elem_id="step1-container"):
        gr.Markdown("<div class='step1-title'>Step 1: Select Crop Type & Variety</div>")
        
        season_radio = gr.Radio(
            choices=SEASON_CHOICES,
            value=OPT_ALL,
            show_label=False,
            interactive=True,
            elem_id="season-tabs"
        )
        
        crop_selector = gr.Radio(
            choices=CROP_CHOICES,
            value=None,
            show_label=False,
            interactive=True,
            elem_id="crop-pills"
        )

    with gr.Row(elem_classes=["three-col-row"]):
        with gr.Column(scale=1):
            en_output = gr.HTML(value=init_en)
            en_audio_container = gr.HTML(value="", visible=False)

        with gr.Column(scale=1):
            gr.Markdown("<div class='step1-title'>Step 2: Upload Crop Photo  |  مرحلہ ۲: تصویر اپلوڈ کریں</div>")
            crop_image = gr.Image(
                type="pil",
                show_label=False,
                elem_id="crop-image-box",
            )

        with gr.Column(scale=1):
            ur_output = gr.HTML(value=init_ur)
            ur_audio_container = gr.HTML(value="", visible=False)

    with gr.Row(elem_classes=["action-row"]):
        submit_btn = gr.Button("Submit / تجزیہ کریں", elem_classes=["btn-submit"])
        clear_btn = gr.Button("Clear / صاف کریں", elem_classes=["btn-neutral"])
        pdf_download_btn = gr.DownloadButton("Download PDF", elem_classes=["btn-neutral"], interactive=False)

    season_radio.change(
        fn=update_season_filter,
        inputs=[season_radio],
        outputs=[crop_selector]
    )

    submit_btn.click(
        fn=process_diagnosis,
        inputs=[crop_image, crop_selector],
        outputs=[en_output, ur_output, state_result, pdf_download_btn, en_audio_container, ur_audio_container, submit_btn],
    )

    clear_btn.click(
        fn=clear_all,
        inputs=[],
        outputs=[season_radio, crop_selector, crop_image, en_output, ur_output, state_result, pdf_download_btn, en_audio_container, ur_audio_container, submit_btn],
    )

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=10).launch()