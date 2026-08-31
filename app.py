import base64
import os
import time
import concurrent.futures

import gradio as gr

from core import (
    ALL_CROPS,
    CROP_NAME_UR,
    CROP_SEASON,
    REPORTS_DIR,
    VOICE_EN,
    VOICE_UR,
    build_pdf_report,
    create_tts_audio,
    diagnose_crop_image,
    generate_speech,
    log_diagnosis,
)

# Serves files in ./fonts/ directly (used by CUSTOM_CSS's @font-face rules
# below) -- must be set before the app starts serving, in both the
# standalone (`python app.py`) and FastAPI-mounted (api.py) cases.
gr.set_static_paths(["fonts"])

# ---------------------------------------------------------------------------
# Text-to-Speech (TTS) Setup & Bilingual Loading Audio
# ---------------------------------------------------------------------------
LOADING_ANNOUNCEMENT_EN = "Your crop photo is being analyzed by our crop detection system. Please wait while we process your request."
LOADING_ANNOUNCEMENT_UR = "ہمارا نظامِ تشخیصِ فصلات آپ کی تصویر کا تجزیہ کر رہا ہے۔ برائے مہربانی چند لمحات انتظار فرمائیے۔"
LOADING_AUDIO_PATH = os.path.join(REPORTS_DIR, 'loading_announcement_bilingual.mp3')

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


# ---------------------------------------------------------------------------
# UI Helpers & Formatting
# ---------------------------------------------------------------------------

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
@font-face {
    font-family: 'Libre Baskerville';
    src: url('gradio_api/file=fonts/LibreBaskerville-Regular.ttf') format('truetype');
    font-weight: 400;
    font-style: normal;
}
@font-face {
    font-family: 'Libre Baskerville';
    src: url('gradio_api/file=fonts/LibreBaskerville-Bold.ttf') format('truetype');
    font-weight: 700;
    font-style: normal;
}
@font-face {
    font-family: 'Libre Baskerville';
    src: url('gradio_api/file=fonts/LibreBaskerville-Italic.ttf') format('truetype');
    font-weight: 400;
    font-style: italic;
}
@font-face {
    font-family: 'Noto Nastaliq Urdu';
    src: url('gradio_api/file=fonts/NotoNastaliqUrdu-Regular.ttf') format('truetype');
    font-weight: 400;
    font-style: normal;
}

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
with gr.Blocks(title="Crop Health Diagnoser") as demo:
    # Injecting CSS this way (a real <style> element in the page) instead of
    # via Blocks(css=...) is deliberate: Blocks(css=...) is silently dropped
    # when this app is mounted under FastAPI via gradio.mount_gradio_app()
    # (as api.py does) instead of called with .launch() directly. A <style>
    # tag inside the page content always renders, in both cases.
    gr.HTML(f"<style>{CUSTOM_CSS}</style>")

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