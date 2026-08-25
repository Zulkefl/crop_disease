import os
import tempfile
import gradio as gr
from fpdf import FPDF
from gtts import gTTS

# Crop Database categorized by season and disease pathology
CROP_DATA = {
    "Chili (Mirch)": {
        "season": "Kharif Crops",
        "diseases": {
            "Chili Leaf Curl Virus": {
                "symptoms": "Upward curling of leaf margins, puckering, reduced leaf size, and overall plant stunting.",
                "control": "Control vector whiteflies using neem oil or insecticide sprays, pull out infected leaves early, and use resistant cultivars."
            },
            "Anthracnose / Fruit Rot": {
                "symptoms": "Dark, sunken circular lesions on mature chili fruits with concentric rings of fungal spores.",
                "control": "Apply copper oxychloride or mancozeb, ensure proper field drainage, and use certified disease-free seeds."
            }
        }
    },
    "Jowar (Sorghum)": {
        "season": "Kharif Crops",
        "diseases": {
            "Grain Mold": {
                "symptoms": "Discolored grains with pink, white, or black fungal crusts on mature panicles.",
                "control": "Harvest timely at physiological maturity, plant mold-tolerant varieties, and avoid late field irrigation."
            },
            "Ergot": {
                "symptoms": "Exudation of sweet sticky honeydew liquid from infected florets followed by hard dark sclerotia formation.",
                "control": "Sow early to evade high-humidity periods during flowering, use clean seed, and apply fungicide at boot leaf stage."
            }
        }
    },
    "Safflower": {
        "season": "Rabi Crops",
        "diseases": {
            "Alternaria Leaf Spot": {
                "symptoms": "Small dark brown concentric leaf spots, brown stem lesions, and infected head bracts.",
                "control": "Practice crop rotation, treat seeds with Thiram before planting, and spray Mancozeb upon initial spot appearance."
            },
            "Fusarium Wilt": {
                "symptoms": "Yellowing of leaves starting from lower whorls, vascular browning inside lower stem, and partial plant wilting.",
                "control": "Plant wilt-resistant seed strains, apply Trichoderma viride to soil, and rotate crops every 3 years."
            }
        }
    },
    "Sunflower": {
        "season": "Rabi Crops",
        "diseases": {
            "Powdery Mildew": {
                "symptoms": "White powdery fungal growth covering leaf surfaces, leading to leaf desiccation and premature drop.",
                "control": "Apply wettable sulfur or systemic triazole fungicides, and maintain adequate row spacing for ventilation."
            },
            "Rust": {
                "symptoms": "Small reddish-brown pustules on undersides of leaves that rupture to release powdery spores.",
                "control": "Destroy post-harvest crop residue, rotate non-host crops, and apply recommended leaf sprays."
            }
        }
    },
    "Turmeric (Haldi)": {
        "season": "Kharif Crops",
        "diseases": {
            "Rhizome Rot": {
                "symptoms": "Water-soaked lesions at the soil level line, yellowing foliage, wilting, and internal decay of seed rhizomes.",
                "control": "Plant on raised beds for drainage, treat rhizomes with Mancozeb solution prior to planting, and prevent waterlogging."
            },
            "Leaf Blotch": {
                "symptoms": "Oval or rectangular reddish-brown spots on upper leaf surfaces that expand and coalesce into dark patches.",
                "control": "Remove and burn affected leaves, spray Copper Oxychloride, and avoid dense canopy overhead watering."
            }
        }
    }
}

CUSTOM_CSS = """
/* Broadened wrapper layout */
#crop-select-wrap { 
    max-width: 850px !important; 
    margin: 0 auto 16px auto !important; 
    width: 100% !important;
}

#crop-select-wrap label span { 
    font-size: 1.05rem !important; 
    font-weight: 700 !important; 
    color: #81c784 !important; 
}

/* Broad, Professional Side-Click Segmented Filter Container */
#season-filter-box { 
    margin-bottom: 16px !important; 
    background: #141c16 !important; 
    border: 1.5px solid #2e4032 !important; 
    border-radius: 10px !important; 
    padding: 14px 18px !important; 
    width: 100% !important;
}

#season-filter-box > label > span {
    font-size: 1rem !important;
    font-weight: 700 !important;
    color: #81c784 !important;
    display: block !important;
    margin-bottom: 8px !important;
}

/* Side-by-side option layout wrapper */
#season-filter-box .options {
    display: flex !important;
    flex-direction: row !important;
    gap: 12px !important;
    width: 100% !important;
}

/* Full-width interactive segment buttons for easy side-clicking */
#season-filter-box label.gr-radio-option,
#season-filter-box .options label {
    flex: 1 1 0 !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    padding: 12px 14px !important;
    background: #1b261f !important;
    border: 1.5px solid #384d3b !important;
    border-radius: 8px !important;
    cursor: pointer !important;
    transition: all 0.2s ease-in-out !important;
    margin: 0 !important;
    text-align: center !important;
}

/* Hover effect */
#season-filter-box .options label:hover {
    background: #253327 !important;
    border-color: #4caf50 !important;
}

/* Active selected state styling */
#season-filter-box .options label.selected,
#season-filter-box input[type="radio"]:checked + span {
    background: #2e7d32 !important;
    color: #ffffff !important;
    font-weight: 700 !important;
}

/* Radio button typography and radio dot hide/align */
#season-filter-box input[type="radio"] {
    margin-right: 8px !important;
    accent-color: #81c784 !important;
}

#season-filter-box label span, 
#season-filter-box span { 
    color: #ffffff !important; 
    font-size: 0.95rem !important; 
    font-weight: 600 !important;
}
"""

def filter_crops_by_season(season_selection):
    """Filters the crop dropdown choices based on the selected season segment."""
    if season_selection == "ALL":
        crops = sorted(list(CROP_DATA.keys()))
    else:
        crops = sorted([crop for crop, info in CROP_DATA.items() if info["season"] == season_selection])
    
    selected_val = crops[0] if crops else None
    return gr.Dropdown(choices=crops, value=selected_val)

def generate_pdf_report(crop, disease_name, symptoms, control):
    """Generates a downloadable PDF report for the diagnostic analysis."""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(0, 10, "Crop Pathology & Diagnostic Analysis Report", ln=True, align="C")
    pdf.ln(8)
    
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 8, f"Target Crop: {crop}", ln=True)
    pdf.cell(0, 8, f"Diagnosed Pathology: {disease_name}", ln=True)
    pdf.ln(4)
    
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 8, "Diagnostic Symptoms:", ln=True)
    pdf.set_font("Arial", '', 11)
    pdf.multi_cell(0, 6, symptoms)
    pdf.ln(4)
    
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 8, "Recommended Integrated Control Measures:", ln=True)
    pdf.set_font("Arial", '', 11)
    pdf.multi_cell(0, 6, control)
    
    clean_crop_name = crop.split()[0].replace("(", "").replace(")", "")
    filename = f"Diagnostic_Report_{clean_crop_name}.pdf"
    filepath = os.path.join(tempfile.gettempdir(), filename)
    pdf.output(filepath)
    return filepath

def generate_audio_output(text_content):
    """Generates a text-to-speech MP3 file for diagnostic output."""
    tts = gTTS(text=text_content, lang='en', slow=False)
    filepath = os.path.join(tempfile.gettempdir(), "diagnostic_audio.mp3")
    tts.save(filepath)
    return filepath

def diagnose_crop(image, selected_crop):
    """Simulates leaf pathology inference and generates outputs."""
    if not selected_crop or selected_crop not in CROP_DATA:
        return "<p style='color:#ef5350;'>Error: Invalid crop selection.</p>", None, None
    
    crop_info = CROP_DATA[selected_crop]
    disease_list = list(crop_info["diseases"].keys())
    
    # Select disease diagnostic details
    selected_disease = disease_list[0]
    disease_details = crop_info["diseases"][selected_disease]
    
    symptoms = disease_details["symptoms"]
    control = disease_details["control"]
    
    # HTML visual output
    html_markup = f"""
    <div style="background: #1e2820; padding: 18px; border-radius: 8px; border: 1.5px solid #384d3b; color: #ffffff;">
        <h3 style="color: #81c784; margin-top: 0;">Diagnostic Analysis Results</h3>
        <p><strong>Selected Specimen:</strong> {selected_crop}</p>
        <p><strong>Identified Condition:</strong> <span style="color: #ffb74d;">{selected_disease}</span></p>
        <hr style="border-color: #384d3b; margin: 12px 0;" />
        <p><strong>Diagnostic Symptoms:</strong></p>
        <p style="color: #e0e0e0; font-size: 0.95rem;">{symptoms}</p>
        <p><strong>Recommended Control Measures:</strong></p>
        <p style="color: #e0e0e0; font-size: 0.95rem;">{control}</p>
    </div>
    """
    
    # Audio summary content
    audio_text = f"Diagnosis complete for {selected_crop}. Detected condition: {selected_disease}. Key symptoms: {symptoms}. Recommended treatment: {control}"
    audio_file = generate_audio_output(audio_text)
    
    # PDF document output
    pdf_file = generate_pdf_report(selected_crop, selected_disease, symptoms, control)
    
    return html_markup, audio_file, pdf_file

# Gradio Interface Construction
with gr.Blocks(css=CUSTOM_CSS, theme=gr.themes.Dark()) as demo:
    gr.HTML("<h1 style='text-align: center; color: #81c784; margin-top: 10px;'>Crop Pathology & Diagnostic Portal</h1>")
    
    with gr.Column(elem_id="crop-select-wrap"):
        season_filter = gr.Radio(
            choices=["ALL", "Rabi Crops", "Kharif Crops"],
            value="ALL",
            label="Filter Crops by Season",
            elem_id="season-filter-box"
        )
        
        crop_dropdown = gr.Dropdown(
            choices=sorted(list(CROP_DATA.keys())),
            value="Chili (Mirch)",
            label="Select Agricultural Crop Specimen",
            interactive=True
        )
    
    with gr.Row():
        with gr.Column():
            image_input = gr.Image(type="filepath", label="Upload Foliage or Specimen Image")
            submit_btn = gr.Button("Analyze Specimen & Diagnose Pathology", variant="primary")
            
        with gr.Column():
            diagnostic_output = gr.HTML(label="Diagnostic Results Summary")
            audio_output = gr.Audio(label="Voice Output Analysis", autoplay=False)
            pdf_output = gr.File(label="Download Diagnostic PDF Report")

    # Dynamic Filter Event Handler
    season_filter.change(
        fn=filter_crops_by_season,
        inputs=[season_filter],
        outputs=[crop_dropdown]
    )
    
    # Main Analysis Event Handler
    submit_btn.click(
        fn=diagnose_crop,
        inputs=[image_input, crop_dropdown],
        outputs=[diagnostic_output, audio_output, pdf_output]
    )

if __name__ == "__main__":
    demo.launch()