import asyncio
import base64
import json
import os
import re
import time
import uuid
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

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
PDF_CROPS = {
    'Wheat': 'reference_docs/7-9-Diseases-of-Wheat.pdf',
    'Rice': 'reference_docs/2-6-Diseases-of-Rice.pdf',
    'Cotton': 'reference_docs/15-17-Diseases-of-Cotton.pdf',
    'Maize': 'reference_docs/10-11-Diseases-of-Maize.pdf',
    'Sugarcane': 'reference_docs/18-21-Diseases-of-Sugarcane.pdf',
    'Soybean': 'reference_docs/24-28-Diseases-of-Oil-Seed.pdf',
    'Groundnut': 'reference_docs/groundnut_disease_diagnostic_guide.pdf',
    'Sesamum': 'reference_docs/22-12--Diseases-of-Sesamum.pdf',
    'Safflower': 'reference_docs/24-28-Diseases-of-safflower.pdf',
    'Sunflower': 'reference_docs/Diseases_of_Sunflower_Guide.pdf',
    'Bajra': 'reference_docs/bajra_diseases_field_guide.pdf',
    'Chili': 'reference_docs/chili_diseases_field_guide.pdf',
    'Jowar': 'reference_docs/jowar_crop_diseases_guide.pdf',
    'Turmeric': 'reference_docs/turmeric_diseases_field_guide.pdf',
}

ALL_CROPS = sorted(list(PDF_CROPS.keys()))
MODEL = 'gemini-3.6-flash'

client = genai.Client(api_key=os.environ['GEMINI_API_KEY'])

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
# Text-to-Speech (TTS) Setup
# ---------------------------------------------------------------------------
LOADING_ANNOUNCEMENT_TEXT = "Your crop photo is being analyzed by our AI diagnostic model. Please wait while we process your request."
LOADING_AUDIO_PATH = os.path.join(REPORTS_DIR, 'loading_announcement.mp3')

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
        generate_speech(LOADING_ANNOUNCEMENT_TEXT, VOICE_EN, LOADING_AUDIO_PATH)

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
        print(f"Error reading audio file for Wavesurfer: {e}")
        return ""

    direction_style = "direction: rtl; text-align: right;" if is_rtl else "direction: ltr; text-align: left;"
    align_style = "justify-content: flex-end;" if is_rtl else "justify-content: flex-start;"
    
    html = f'''
    <div style="background: linear-gradient(145deg, #1e2a22, #16201a); border: 1px solid #2e4032; border-radius: 12px; padding: 16px; margin-top: 14px; box-shadow: 0 4px 12px rgba(0,0,0,0.35); {direction_style}">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px;">
            <span style="font-size: 0.85rem; color: #81c784; font-weight: 600; letter-spacing: 0.3px;">{label_text}</span>
            <span id="time-{player_id}" style="font-size: 0.75rem; color: #a0b0a3; font-family: monospace; background: #121814; padding: 2px 8px; border-radius: 4px; border: 1px solid #253327;">00:00 / 00:00</span>
        </div>
        
        <div id="{player_id}" style="width: 100%; min-height: 48px; cursor: pointer;"></div>
        
        <div style="display: flex; gap: 10px; margin-top: 12px; align-items: center; {align_style}">
            <button onclick="window.togglePlayWave('{player_id}')" id="btn-play-{player_id}" style="background: #2e7d32; color: #ffffff; border: none; width: 38px; height: 38px; border-radius: 50%; cursor: pointer; display: flex; align-items: center; justify-content: center; transition: background 0.2s ease, transform 0.1s ease; box-shadow: 0 2px 6px rgba(0,0,0,0.25);" title="Play / Pause">
                <svg id="icon-play-{player_id}" width="16" height="16" viewBox="0 0 24 24" fill="currentColor"><path d="M8 5v14l11-7z"/></svg>
                <svg id="icon-pause-{player_id}" width="16" height="16" viewBox="0 0 24 24" fill="currentColor" style="display:none;"><path d="M6 19h4V5H6v14zm8-14v14h4V5h-4z"/></svg>
            </button>
            
            <button onclick="window.stopWave('{player_id}')" style="background: #253327; color: #a0b0a3; border: 1px solid #384d3b; width: 34px; height: 34px; border-radius: 50%; cursor: pointer; display: flex; align-items: center; justify-content: center; transition: background 0.2s ease;" title="Stop">
                <svg width="12" height="12" viewBox="0 0 24 24" fill="currentColor"><path d="M6 6h12v12H6z"/></svg>
            </button>
        </div>
    </div>
    <script>
        (function() {{
            if (!window.wavesurferInstances) window.wavesurferInstances = {{}};
            
            function fmtTime(sec) {{
                if (isNaN(sec) || !isFinite(sec)) return '00:00';
                const m = Math.floor(sec / 60);
                const s = Math.floor(sec % 60);
                return (m < 10 ? '0' + m : m) + ':' + (s < 10 ? '0' + s : s);
            }}

            function updateTimeDisplay(ws) {{
                const timeEl = document.getElementById('time-{player_id}');
                if (timeEl && ws) {{
                    const cur = fmtTime(ws.getCurrentTime());
                    const dur = fmtTime(ws.getDuration());
                    timeEl.innerText = cur + ' / ' + dur;
                }}
            }}

            function initPlayer() {{
                if (typeof WaveSurfer === 'undefined') {{
                    setTimeout(initPlayer, 100);
                    return;
                }}
                if (window.wavesurferInstances['{player_id}']) {{
                    try {{ window.wavesurferInstances['{player_id}'].destroy(); }} catch(e) {{}}
                }}
                const ws = WaveSurfer.create({{
                    container: '#{player_id}',
                    waveColor: '#2e4032',
                    progressColor: '#81c784',
                    cursorColor: '#a7f3d0',
                    cursorWidth: 2,
                    barWidth: 3,
                    barGap: 3,
                    barRadius: 3,
                    height: 48,
                    url: 'data:audio/mp3;base64,{b64_data}'
                }});

                ws.on('ready', function() {{ updateTimeDisplay(ws); }});
                ws.on('audioprocess', function() {{ updateTimeDisplay(ws); }});
                ws.on('seeking', function() {{ updateTimeDisplay(ws); }});
                
                ws.on('play', function() {{
                    const p = document.getElementById('icon-play-{player_id}');
                    const pa = document.getElementById('icon-pause-{player_id}');
                    if (p) p.style.display = 'none';
                    if (pa) pa.style.display = 'inline-block';
                }});

                ws.on('pause', function() {{
                    const p = document.getElementById('icon-play-{player_id}');
                    const pa = document.getElementById('icon-pause-{player_id}');
                    if (p) p.style.display = 'inline-block';
                    if (pa) pa.style.display = 'none';
                }});

                ws.on('finish', function() {{
                    const p = document.getElementById('icon-play-{player_id}');
                    const pa = document.getElementById('icon-pause-{player_id}');
                    if (p) p.style.display = 'inline-block';
                    if (pa) pa.style.display = 'none';
                    ws.setTime(0);
                    updateTimeDisplay(ws);
                }});
                
                window.wavesurferInstances['{player_id}'] = ws;
            }}
            initPlayer();
        }})();

        if (!window.togglePlayWave) {{
            window.togglePlayWave = function(id) {{
                const ws = window.wavesurferInstances[id];
                if (ws) ws.playPause();
            }};
        }}
        if (!window.stopWave) {{
            window.stopWave = function(id) {{
                const ws = window.wavesurferInstances[id];
                if (ws) {{
                    ws.stop();
                    ws.setTime(0);
                }}
            }};
        }}
    </script>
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
# Reference Parsing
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

_unique_reference_paths = set(PDF_CROPS.values())
_loaded_reference_texts = {path: load_reference_text(path) for path in _unique_reference_paths}
reference_texts = {name: _loaded_reference_texts.get(path, "") for name, path in PDF_CROPS.items()}

# ---------------------------------------------------------------------------
# System Prompt & Diagnosis Logic
# ---------------------------------------------------------------------------
SYSTEM_PROMPT_TEMPLATE = '''You are an expert plant pathologist examining a photo submitted as a <<CROP_NAME>> crop photo.

STEP 1 — Crop Identity Check:
Determine whether the photo plausibly shows a <<CROP_NAME>> plant. Only flag a mismatch if reasonably confident.

STEP 2 — Field Diagnostic & Analysis (ONLY if Step 1 found no mismatch):
Examine the image carefully for visible disease symptoms using strictly verified facts from the reference document below.

OUTPUT INSTRUCTIONS FOR DIAGNOSIS:
1. Crop Name: State the standard crop name formatted naturally for English and native Urdu script.
2. Disease Name: Identify the exact plant disease in English and Urdu.
3. Symptoms: Provide a clear, valuable, and detailed description of observable field symptoms.
4. Diagnosis: Provide a real-life diagnostic analysis and practical field solution (replaces general management) explaining the root cause, prognosis, and actionable remedy.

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
    system_prompt = build_system_prompt(crop_name, reference_texts.get(crop_name, ""))
    response = generate_with_retry(
        model=MODEL,
        contents=[f'Examine this {crop_name.lower()} photo and return the JSON described.', pil_image],
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            max_output_tokens=800,
            response_mime_type='application/json',
            response_schema=DiagnosisSchema,
            thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.MINIMAL),
        ),
    )
    result = parse_json_response(response.text)
    if 'error' not in result:
        result['detected_crop'] = crop_name
    return result

# ---------------------------------------------------------------------------
# UI Helpers & Custom Formatting
# ---------------------------------------------------------------------------
CROP_NAME_UR = {
    'Wheat': 'گندم', 'Rice': 'چاول', 'Cotton': 'کپاس', 'Maize': 'مکئی',
    'Sugarcane': 'گنا', 'Soybean': 'سویابین', 'Groundnut': 'مونگ پھلی',
    'Sesamum': 'تل', 'Safflower': 'کسم', 'Sunflower': 'سورج مکھی',
    'Bajra': 'باجرہ', 'Chili': 'مرچ', 'Jowar': 'جوار', 'Turmeric': 'ہلدی',
}

CROP_CHOICES = [(f'{crop}  —  {CROP_NAME_UR[crop]}', crop) for crop in ALL_CROPS]

CUSTOM_CSS = '''
@import url('https://fonts.googleapis.com/css2?family=Noto+Nastaliq+Urdu:wght@400;700&family=Libre+Baskerville:ital,wght@0,400;0,700;1,400&display=swap');

html, body {
    overflow-y: auto !important;
    height: auto !important;
    min-height: 100% !important;
    background-color: #121814 !important;
}

*, html, body, .gradio-container, .gradio-container * {
    font-family: 'Libre Baskerville', 'Noto Nastaliq Urdu', Georgia, serif !important;
}

.gradio-container {
    max-width: 1280px !important;
    margin: 0 auto !important;
    background-color: #121814 !important;
    padding-bottom: 40px !important;
}

#crop-select-wrap, 
#crop-select-wrap *, 
#crop-select-wrap select, 
#crop-select-wrap input,
#crop-select-wrap .wrap,
#crop-select-wrap .wrap-inner,
#crop-select-wrap .single-select {
    cursor: pointer !important;
}

#crop-select-wrap { max-width: 600px; margin: 0 auto 16px auto; }
#crop-select-wrap label span { font-size: 1rem !important; font-weight: 600 !important; color: #81c784 !important; }
#crop-select-wrap select, #crop-select-wrap input { font-size: 1.05rem !important; color: #ffffff !important; background-color: #1b241e !important; border: 1.5px solid #2e4032 !important; border-radius: 8px !important; }

.three-col-row { display: flex !important; flex-direction: row !important; gap: 16px !important; width: 100% !important; }
.three-col-row > div { flex: 1 1 0 !important; min-width: 0 !important; }

.result-card { background: #1b241e; border: 1.5px solid #2e4032; border-radius: 12px; padding: 20px; min-height: 320px; max-height: 420px; overflow-y: auto !important; }
.urdu-block { direction: rtl !important; text-align: right !important; font-family: 'Noto Nastaliq Urdu', serif !important; line-height: 2.3 !important; color: #e4ebe5; }
.en-block { direction: ltr !important; text-align: left !important; font-family: 'Libre Baskerville', Georgia, serif !important; line-height: 1.8 !important; color: #e4ebe5; }

.card-header-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1px solid #2e4032;
    padding-bottom: 8px;
    margin-bottom: 14px;
}

.card-header-row h3 {
    margin: 0 !important;
    color: #81c784 !important;
    border: none !important;
    padding: 0 !important;
}

#crop-image-box { border: 2px dashed #388e3c !important; border-radius: 12px !important; background: #161e17 !important; min-height: 380px !important; }

.action-row { display: flex !important; gap: 14px !important; margin-top: 20px !important; }
.action-row button, .action-row a { flex: 1 1 0 !important; height: 50px !important; font-size: 1.05rem !important; font-weight: 600 !important; border-radius: 8px !important; cursor: pointer !important; }
.btn-submit { background: linear-gradient(135deg, #2e7d32, #1b5e20) !important; color: #ffffff !important; border: none !important; }
.btn-neutral { background: #253327 !important; color: #e4ebe5 !important; border: 1px solid #384d3b !important; }

.card-loader-container { display: flex; flex-direction: column; align-items: center; justify-content: center; min-height: 200px; }
.loader-wrapper { position: relative; display: flex; align-items: center; justify-content: center; width: 120px; height: 120px; border-radius: 50%; }
.loader-circle { position: absolute; top: 0; left: 0; width: 100%; aspect-ratio: 1 / 1; border-radius: 50%; animation: loader-combined 2.3s linear infinite; }
@keyframes loader-combined {
    0% { transform: rotate(90deg); box-shadow: 0 6px 12px 0 #81c784 inset; }
    50% { transform: rotate(270deg); box-shadow: 0 6px 12px 0 #66bb6a inset; }
    100% { transform: rotate(450deg); box-shadow: 0 6px 12px 0 #81c784 inset; }
}
'''

HEAD_JS = '<script src="https://unpkg.com/wavesurfer.js@7"></script>'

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
        <h3>تجزیہ ہو رہا ہے...</h3>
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
    <div>Upload a crop photo in Step 2 and click <b>Submit</b> to analyze disease.</div>
    ''')
    ur = urdu_block('''
    <div class="card-header-row">
        <h3>تشخیص کا نتیجہ</h3>
    </div>
    <div>مرحلہ 2 میں تصویر اپلوڈ کریں اور بیماری کی تشخیص کے لیے <b>تجزیہ کریں</b> پر کلک کریں۔</div>
    ''')
    return en, ur

def format_mismatch(crop_name, crop_name_ur, likely_en, likely_ur):
    en_html = english_block(f'''
    <div class="card-header-row">
        <h3 style="color: #e57373 !important;">Mismatch Detected</h3>
    </div>
    <p><b>Crop:</b> <b>{crop_name}</b></p>
    <p>Photo does not match <b>{crop_name}</b>. It appears to show <b>{likely_en or "a different crop"}</b>.</p>
    ''')
    
    ur_html = urdu_block(f'''
    <div class="card-header-row">
        <h3 style="color: #e57373 !important;">غیر متعلقہ تصویر</h3>
    </div>
    <p><b>فصل:</b> <b>{crop_name_ur}</b></p>
    <p>یہ تصویر <b>{crop_name_ur}</b> کی معلوم نہیں ہوتی۔ یہ <b>{likely_ur or likely_en or "کسی اور فصل"}</b> کی معلوم ہوتی ہے۔</p>
    ''')
    
    en_text = f"Mismatch detected. Selected crop is {crop_name}. However, the uploaded photo does not match {crop_name}. It appears to show {likely_en or 'a different crop'}."
    ur_text = f"غیر متعلقہ تصویر۔ منتخب کردہ فصل {crop_name_ur} ہے۔ یہ تصویر {crop_name_ur} کی معلوم نہیں ہوتی۔"
    
    return en_html, ur_html, en_text, ur_text

def format_healthy(crop_name, crop_name_ur):
    en_html = english_block(f'''
    <div class="card-header-row">
        <h3>Healthy Crop</h3>
    </div>
    <p><b>Crop:</b> <b>{crop_name}</b></p>
    <p><b style="color: #66bb6a;">Disease: None (Healthy)</b></p>
    <p>The uploaded photo shows no visible signs of disease or infection.</p>
    ''')
    
    ur_html = urdu_block(f'''
    <div class="card-header-row">
        <h3>صحت مند فصل</h3>
    </div>
    <p><b>فصل:</b> <b>{crop_name_ur}</b></p>
    <p><b style="color: #66bb6a;">بیماری: کوئی نہیں (صحت مند)</b></p>
    <p>اپلوڈ کی گئی تصویر میں بیماری کی کوئی علامات ظاہر نہیں ہوئی ہیں۔</p>
    ''')
    
    en_text = f"Healthy Crop. Crop: {crop_name}. The uploaded photo shows no visible signs of disease or infection."
    ur_text = f"صحت مند فصل۔ فصل: {crop_name_ur}۔ اپلوڈ کی گئی تصویر میں بیماری کی کوئی علامات ظاہر نہیں ہوئی ہیں۔"
    
    return en_html, ur_html, en_text, ur_text

def format_disease(result, crop_name, crop_name_ur):
    disease_en = result.get('disease_name_en', 'Unknown')
    disease_ur = result.get('disease_name_ur', 'نامعلوم')
    symptoms_en = result.get('symptoms_en', '')
    symptoms_ur = result.get('symptoms_ur', '')
    diagnosis_en = result.get('diagnosis_en', '')
    diagnosis_ur = result.get('diagnosis_ur', '')

    en_html = english_block(f'''
    <div class="card-header-row">
        <h3>Diagnostic Output</h3>
    </div>
    <p style="margin-bottom: 6px;"><b>Crop:</b> <b>{crop_name}</b></p>
    <p style="margin-bottom: 12px;"><b>Disease:</b> <b style="color: #ffb74d;">{disease_en}</b></p>
    <p style="margin-bottom: 10px;"><b>Symptoms:</b> {symptoms_en}</p>
    <p style="margin-bottom: 0;"><b>Diagnosis:</b> {diagnosis_en}</p>
    ''')
    
    ur_html = urdu_block(f'''
    <div class="card-header-row">
        <h3>تشخیصی آؤٹ پٹ</h3>
    </div>
    <p style="margin-bottom: 6px;"><b>فصل:</b> <b>{crop_name_ur}</b></p>
    <p style="margin-bottom: 12px;"><b>بیماری:</b> <b style="color: #ffb74d;">{disease_ur}</b></p>
    <p style="margin-bottom: 10px;"><b>علامات:</b> {symptoms_ur}</p>
    <p style="margin-bottom: 0;"><b>تشخیص:</b> {diagnosis_ur}</p>
    ''')

    en_text = f"Crop: {crop_name}. Disease: {disease_en}. Symptoms: {symptoms_en}. Real-life Diagnosis: {diagnosis_en}"
    ur_text = f"فصل: {crop_name_ur}۔ بیماری: {disease_ur}۔ علامات: {symptoms_ur}۔ تشخیص: {diagnosis_ur}"

    return en_html, ur_html, en_text, ur_text

# ---------------------------------------------------------------------------
# PDF Report Generation
# ---------------------------------------------------------------------------
def build_pdf_report(result, pil_image, crop_name, crop_name_ur):
    pdf = FPDF(format='A4')
    pdf.add_page()

    en_font = 'Helvetica'
    has_bold = False

    if os.path.isfile(BASKERVILLE_REGULAR_PATH):
        try:
            pdf.add_font('Baskerville', '', BASKERVILLE_REGULAR_PATH)
            en_font = 'Baskerville'
            if os.path.isfile(BASKERVILLE_BOLD_PATH):
                pdf.add_font('Baskerville', 'B', BASKERVILLE_BOLD_PATH)
                has_bold = True
        except Exception:
            en_font = 'Helvetica'

    pdf.set_font(en_font, 'B' if has_bold or en_font == 'Helvetica' else '', 18)
    pdf.cell(0, 10, 'Crop Health Diagnostic Report', ln=True, align='C')
    
    temp_img_path = None
    if pil_image:
        temp_img_path = os.path.join(REPORTS_DIR, f'temp_{uuid.uuid4().hex}.jpg')
        pil_image.save(temp_img_path)
        pdf.image(temp_img_path, x=70, w=70)
        pdf.ln(6)

    disease_en = result.get('disease_name_en', 'Healthy' if not result.get('has_disease') else 'Unknown')
    pdf.set_font(en_font, '', 10)
    pdf.multi_cell(0, 5, f'Crop: {crop_name}\nDisease: {disease_en}\nSymptoms: {result.get("symptoms_en", "None")}\nDiagnosis: {result.get("diagnosis_en", "None")}')

    out_path = os.path.join(REPORTS_DIR, f"report_{uuid.uuid4().hex[:6]}.pdf")
    pdf.output(out_path)

    if temp_img_path and os.path.exists(temp_img_path):
        try:
            os.remove(temp_img_path)
        except Exception:
            pass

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
            gr.update(value="", visible=False)
        )
        return

    yield (
        get_loader_html_en(),
        get_loader_html_ur(),
        None,
        gr.update(interactive=False),
        gr.update(value="", visible=False),
        gr.update(value="", visible=False)
    )

    try:
        res = diagnose_crop_image(pil_image, crop_choice)
        log_diagnosis(crop_choice, res)
        crop_ur = CROP_NAME_UR.get(crop_choice, crop_choice)

        if not res.get('image_matches_selected_crop', True):
            en_html, ur_html, en_text, ur_text = format_mismatch(crop_choice, crop_ur, res.get('likely_actual_crop_en'), res.get('likely_actual_crop_ur'))
        elif not res.get('has_disease', False):
            en_html, ur_html, en_text, ur_text = format_healthy(crop_choice, crop_ur)
        else:
            en_html, ur_html, en_text, ur_text = format_disease(res, crop_choice, crop_ur)

        pdf_path = build_pdf_report(res, pil_image, crop_choice, crop_ur)

        en_audio_file = create_tts_audio(en_text, lang='en')
        ur_audio_file = create_tts_audio(ur_text, lang='ur')

        en_wave_html = build_wavesurfer_player_html(en_audio_file, "wave-player-en", "Wavesurfer.js Audio Summary (EN)", is_rtl=False)
        ur_wave_html = build_wavesurfer_player_html(ur_audio_file, "wave-player-ur", "Wavesurfer.js صوتی خلاصہ", is_rtl=True)

        yield (
            en_html,
            ur_html,
            res,
            gr.update(value=pdf_path, interactive=True),
            gr.update(value=en_wave_html, visible=True),
            gr.update(value=ur_wave_html, visible=True)
        )

    except Exception as e:
        yield (
            english_block(f'<div>Error processing image: {str(e)}</div>'),
            urdu_block('<div>تصویر کی پروسیسنگ میں خرابی پیش آئی۔</div>'),
            None,
            gr.update(interactive=False),
            gr.update(value="", visible=False),
            gr.update(value="", visible=False)
        )

def clear_all():
    en, ur = format_initial_state()
    return (
        None, None, en, ur, None,
        gr.update(value=None, interactive=False),
        gr.update(value="", visible=False),
        gr.update(value="", visible=False)
    )

init_en, init_ur = format_initial_state()

# ---------------------------------------------------------------------------
# Gradio Interface
# ---------------------------------------------------------------------------
with gr.Blocks(css=CUSTOM_CSS, head=HEAD_JS, title="Crop Health Diagnoser") as demo:
    state_result = gr.State()

    gr.Markdown(
        "<h1 style='text-align: center; color: #81c784; margin-bottom: 4px; font-size: 2.2rem;'>Crop Health Diagnoser</h1>"
        "<p style='text-align: center; color: #b0bec5; margin-top: 0; font-size: 1rem;'>AI-Powered Bilingual Crop Disease Detection & Advice</p>"
    )

    with gr.Row():
        with gr.Column(scale=1): pass
        with gr.Column(scale=2, elem_id="crop-select-wrap"):
            crop_dropdown = gr.Dropdown(
                choices=CROP_CHOICES,
                value=None,
                label="Step 1: Select Crop  |  مرحلہ ۱: فصل منتخب کریں",
                interactive=True,
            )
        with gr.Column(scale=1): pass

    with gr.Row(elem_classes=["three-col-row"]):
        # English Output Column
        with gr.Column(scale=1):
            en_output = gr.HTML(value=init_en)
            en_audio_container = gr.HTML(value="", visible=False)

        # Image Upload Column
        with gr.Column(scale=1):
            crop_image = gr.Image(
                type="pil",
                label="Step 2: Upload Crop Photo  |  مرحلہ ۲: تصویر اپلوڈ کریں",
                elem_id="crop-image-box",
            )

        # Urdu Output Column
        with gr.Column(scale=1):
            ur_output = gr.HTML(value=init_ur)
            ur_audio_container = gr.HTML(value="", visible=False)

    with gr.Row(elem_classes=["action-row"]):
        submit_btn = gr.Button("Submit / تجزیہ کریں", elem_classes=["btn-submit"])
        clear_btn = gr.Button("Clear / صاف کریں", elem_classes=["btn-neutral"])
        pdf_download_btn = gr.DownloadButton("Download PDF", elem_classes=["btn-neutral"], interactive=False)

    submit_btn.click(
        fn=process_diagnosis,
        inputs=[crop_image, crop_dropdown],
        outputs=[en_output, ur_output, state_result, pdf_download_btn, en_audio_container, ur_audio_container],
    )

    clear_btn.click(
        fn=clear_all,
        inputs=[],
        outputs=[crop_dropdown, crop_image, en_output, ur_output, state_result, pdf_download_btn, en_audio_container, ur_audio_container],
    )

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=10).launch()