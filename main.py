import streamlit as st
import requests
import base64
from io import BytesIO
from PIL import Image
from openai import OpenAI

# ======== CONFIG ========
API_KEY = st.secrets["OPENROUTER_API_KEY"]
IMAGE_MODEL = "google/gemini-2.5-flash-image-preview"
TEXT_MODEL = "google/gemini-2.5-flash-lite"
BASE_URL = "https://openrouter.ai/api/v1/chat/completions"
REFERER = "https://yourwebsite.com"
SITE_TITLE = "Christmas Tree Decorator"

# Initialize session state
if 'tree_image' not in st.session_state:
    st.session_state.tree_image = None
if 'tree_description' not in st.session_state:
    st.session_state.tree_description = ""
if 'ornament_images' not in st.session_state:
    st.session_state.ornament_images = []
if 'ornament_descriptions' not in st.session_state:
    st.session_state.ornament_descriptions = []
if 'text_decorations' not in st.session_state:
    st.session_state.text_decorations = []
if 'generated_prompt' not in st.session_state:
    st.session_state.generated_prompt = ""
if 'generated_prompt_english' not in st.session_state:
    st.session_state.generated_prompt_english = ""

# ======== TRANSLATION FUNCTIONS ========
def translate_text(text, target_language="en"):
    """Translate text using Gemini API"""
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=API_KEY,
    )
    
    try:
        completion = client.chat.completions.create(
            extra_headers={
                "HTTP-Referer": REFERER,
                "X-Title": SITE_TITLE,
            },
            model=TEXT_MODEL,
            messages=[
                {"role": "system", "content": f"You are a professional translator. Translate the following text to {target_language}. Only return the translation, no explanations."},
                {"role": "user", "content": text}
            ]
        )
        return completion.choices[0].message.content.strip()
    except Exception as e:
        st.error(f"Errore di traduzione: {str(e)}")
        return text

# ======== HELPER FUNCTIONS ========
def generate_prompt_with_ai(tree_desc, ornament_descs, text_decorations):
    """Generate a rich decoration prompt using Gemini text API, referencing uploaded images"""
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=API_KEY,
    )
    
    # Translate Italian inputs to English for the AI
    tree_desc_en = translate_text(tree_desc, "English")
    ornament_descs_en = [translate_text(desc, "English") for desc in ornament_descs if desc]
    text_decorations_en = [translate_text(dec, "English") for dec in text_decorations if dec]
    
    # 🧩 Build a detailed structured context for Gemini
    context = f"Christmas Tree Description:\n- {tree_desc_en}\n\n"
    
    if ornament_descs_en:
        context += "Descriptions of Uploaded Ornament/Decoration Images (visual references):\n"
        for i, desc in enumerate(ornament_descs_en, 1):
            context += f"  {i}. {desc}\n"
    else:
        context += "No separate ornament images uploaded.\n"
    
    if text_decorations_en:
        context += "\nText-Based Additional Decorations Requested:\n"
        for dec in text_decorations_en:
            context += f"  - {dec}\n"
    
    # 🧠 Prompt request for Gemini text model
    prompt_request = f"""
You are an expert Christmas tree decorator helping generate a prompt for an AI image generation model.

Here is the information about the tree and its decorations:

{context}

Your task:
1. Create a detailed and visually descriptive prompt for an AI image generation model.
2. The generated image model will **also receive the uploaded images** (the tree and ornament images) — so **refer to them as visual references**.
3. Ensure the prompt explicitly mentions that the uploaded images should be used as reference for the tree structure, decoration placement, and overall composition.
4. Include details about lighting, color harmony, texture, and festive atmosphere.
5. Maintain realism and cohesion between the uploaded tree and the suggested decorations.
6. If any additional decorations (from text inputs) were listed, include them naturally in the final composition.
7. Focus on creating a beautiful, balanced, and festive Christmas tree decoration.

💬 Output Format:
Write only the prompt (no explanations). Make sure the text clearly states that the uploaded images represent the actual tree and reference decorations.
    """

    try:
        completion = client.chat.completions.create(
            extra_headers={
                "HTTP-Referer": REFERER,
                "X-Title": SITE_TITLE,
            },
            model=TEXT_MODEL,
            messages=[
                {"role": "system", "content": "You are an expert prompt engineer specializing in Christmas tree decoration rendering prompts."},
                {"role": "user", "content": prompt_request}
            ]
        )
        base_prompt = completion.choices[0].message.content.strip()
        
        # Add strict instruction to only use specified items
        strict_instruction = "\n\nIMPORTANT CONSTRAINT: You must ONLY use the decorations and ornaments that are shown in the uploaded images or explicitly listed in the additional decorations text list. DO NOT add any other decorations, ornaments, or items that were not provided. Only arrange and place the specified items on the tree."
        
        prompt_english = base_prompt + strict_instruction
        
        # Translate to Italian for display
        prompt_italian = translate_text(prompt_english, "Italian")
        
        return prompt_italian, prompt_english
    except Exception as e:
        st.error(f"Errore nella generazione del prompt: {str(e)}")
        return None, None


def generate_tree_decoration(prompt_english, tree_image, ornament_images):
    """Generate decorated tree image using Gemini"""
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": REFERER,
        "X-Title": SITE_TITLE
    }

    # Prepare prompt + uploaded images
    content_blocks = [{"type": "text", "text": prompt_english}]
    
    # Add tree image first
    if tree_image:
        img_b64 = base64.b64encode(tree_image.getvalue()).decode("utf-8")
        mime_type = tree_image.type or "image/png"
        content_blocks.append({
            "type": "image_url",
            "image_url": {"url": f"data:{mime_type};base64,{img_b64}"}
        })
    
    # Add ornament images
    for img in ornament_images:
        img_b64 = base64.b64encode(img.getvalue()).decode("utf-8")
        mime_type = img.type or "image/png"
        content_blocks.append({
            "type": "image_url",
            "image_url": {"url": f"data:{mime_type};base64,{img_b64}"}
        })

    payload = {
        "model": IMAGE_MODEL,
        "messages": [
            {"role": "user", "content": content_blocks}
        ],
        "modalities": ["image", "text"],
        "image_config": {"aspect_ratio": "16:9"}
    }

    response = requests.post(BASE_URL, headers=headers, json=payload)
    if response.status_code != 200:
        st.error(f"❌ Errore: {response.text}")
        return None

    result = response.json()
    if not result.get("choices"):
        st.warning("⚠️ Nessuna scelta trovata nella risposta.")
        return None

    message = result["choices"][0].get("message", {})
    images_list = message.get("images")

    if not images_list:
        st.warning("⚠️ Nessuna immagine trovata nella risposta API.")
        return None

    image_data = images_list[0]["image_url"]["url"]

    # Decode base64 image
    if image_data.startswith("data:image"):
        base64_data = image_data.split(",")[1]
        image_bytes = base64.b64decode(base64_data)
    else:
        image_bytes = requests.get(image_data).content

    return image_bytes


# ======== STREAMLIT UI ========
st.set_page_config(page_title="AI Decoration Designer – Christmas Edition (DecoVision Prototype)", layout="wide", page_icon="🎄")

# Custom CSS for beautiful UI
st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 1rem 0;
        background: linear-gradient(90deg, #165B33 0%, #BB2528 100%);
        color: white;
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    .section-header {
        background: linear-gradient(90deg, #76B947 0%, #C41E3A 100%);
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
    .image-container {
        border: 2px solid #e0e0e0;
        border-radius: 10px;
        padding: 1rem;
        margin: 1rem 0;
        background: #f9f9f9;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header"><h1>Powered by Digital Dream Works — Developed for Deco Allestimenti (Internal POC)</h1></div>', unsafe_allow_html=True)

# ======== STEP 1: TREE IMAGE (MANDATORY) ========
st.markdown('<h2 class="section-header">🎄 Passo 1: Carica il Tuo Albero di Natale</h2>', unsafe_allow_html=True)

col1, col2 = st.columns([1, 2])

with col1:
    tree_file = st.file_uploader(
        "Carica l'immagine dell'albero di Natale (Obbligatorio)*",
        type=["png", "jpg", "jpeg"],
        key="tree_uploader",
        help="Carica un'immagine del tuo albero di Natale"
    )
    
    if tree_file:
        st.session_state.tree_image = tree_file
        st.success("✅ Immagine dell'albero caricata!")

with col2:
    if st.session_state.tree_image:
        st.image(st.session_state.tree_image, caption="Il Tuo Albero di Natale", use_container_width=True)
        st.session_state.tree_description = st.text_input(
            "Descrivi questo albero:",
            value=st.session_state.tree_description,
            placeholder="es., Albero di pino alto 2 metri, albero artificiale snello, ecc.",
            key="tree_desc"
        )

st.divider()

# ======== STEP 2: ORNAMENT IMAGES (OPTIONAL, UP TO 4) ========
st.markdown('<h2 class="section-header">🎨 Passo 2: Carica Addobbi/Decorazioni (Opzionale, fino a 4)</h2>', unsafe_allow_html=True)

ornament_files = st.file_uploader(
    "Carica immagini di addobbi/decorazioni (0-4 immagini)",
    type=["png", "jpg", "jpeg"],
    accept_multiple_files=True,
    key="ornament_uploader",
    help="Carica immagini di addobbi o decorazioni che vuoi utilizzare"
)

if ornament_files:
    if len(ornament_files) > 4:
        st.warning("⚠️ Massimo 4 immagini di addobbi consentite. Verranno utilizzate solo le prime 4.")
        ornament_files = ornament_files[:4]
    
    st.session_state.ornament_images = ornament_files
    st.session_state.ornament_descriptions = [None] * len(ornament_files)

if st.session_state.ornament_images:
    cols = st.columns(min(len(st.session_state.ornament_images), 2))
    for idx, orn_img in enumerate(st.session_state.ornament_images):
        with cols[idx % 2]:
            st.markdown(f'<div class="image-container">', unsafe_allow_html=True)
            st.image(orn_img, caption=f"Addobbo {idx + 1}", use_container_width=True)
            desc = st.text_input(
                f"Descrivi l'addobbo {idx + 1}:",
                key=f"orn_desc_{idx}",
                placeholder="es., Palline di vetro rosse, stella dorata per la cima, fili argentati, ecc."
            )
            st.session_state.ornament_descriptions[idx] = desc
            
            if st.button(f"🗑️ Rimuovi Addobbo {idx + 1}", key=f"remove_{idx}"):
                st.session_state.ornament_images.pop(idx)
                st.session_state.ornament_descriptions.pop(idx)
                st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)

st.divider()

# ======== STEP 3: TEXT-BASED DECORATIONS ========
st.markdown('<h2 class="section-header">✍️ Passo 3: Aggiungi Decorazioni Aggiuntive (Basate su Testo)</h2>', unsafe_allow_html=True)

st.write("Descrivi le decorazioni che vuoi includere (senza caricare immagini)")

col1, col2 = st.columns([3, 1])
with col1:
    new_decoration = st.text_input("Aggiungi una decorazione:", key="new_text_decoration", placeholder="es., Luci bianche a filo, addobbi in legno, bastoncini di zucchero, ecc.")
with col2:
    st.write("")
    st.write("")
    if st.button("➕ Aggiungi", key="add_text_dec"):
        if new_decoration.strip():
            st.session_state.text_decorations.append(new_decoration)
            st.rerun()

if st.session_state.text_decorations:
    st.write("**Decorazioni aggiunte:**")
    for idx, dec in enumerate(st.session_state.text_decorations):
        col1, col2 = st.columns([5, 1])
        with col1:
            st.write(f"• {dec}")
        with col2:
            if st.button("➖", key=f"remove_text_{idx}"):
                st.session_state.text_decorations.pop(idx)
                st.rerun()

st.divider()

# ======== STEP 4: GENERATE PROMPT ========
st.markdown('<h2 class="section-header">🤖 Passo 4: Genera il Prompt AI</h2>', unsafe_allow_html=True)

if st.button("✨ Genera Prompt con AI", type="primary"):
    if not st.session_state.tree_image:
        st.error("❌ Per favore, carica prima un'immagine dell'albero di Natale!")
    elif not st.session_state.tree_description.strip():
        st.error("❌ Per favore, descrivi il tuo albero!")
    else:
        with st.spinner("🎨 L'AI sta creando il tuo prompt di decorazione..."):
            # Collect all descriptions
            orn_descs = [desc for desc in st.session_state.ornament_descriptions if desc and desc.strip()]
            
            generated_it, generated_en = generate_prompt_with_ai(
                st.session_state.tree_description,
                orn_descs,
                st.session_state.text_decorations
            )
            
            if generated_it and generated_en:
                st.session_state.generated_prompt = generated_it
                st.session_state.generated_prompt_english = generated_en
                st.success("✅ Prompt generato con successo!")

# Display and allow editing of prompt
if st.session_state.generated_prompt:
    st.write("**Prompt Generato dall'AI (Modificabile):**")
    final_prompt_it = st.text_area(
        "Modifica il prompt se necessario:",
        value=st.session_state.generated_prompt,
        height=200,
        key="final_prompt"
    )
    st.session_state.generated_prompt = final_prompt_it

st.divider()

# ======== STEP 5: GENERATE DECORATION ========
st.markdown('<h2 class="section-header">🚀 Passo 5: Genera il Tuo Albero Decorato</h2>', unsafe_allow_html=True)

if st.button("🎄 Genera Decorazione Albero", type="primary", disabled=not st.session_state.generated_prompt):
    if not st.session_state.tree_image:
        st.error("❌ Per favore, carica un'immagine dell'albero di Natale!")
    elif not st.session_state.generated_prompt.strip():
        st.error("❌ Per favore, genera prima un prompt!")
    else:
        with st.spinner("✨ Sto decorando il tuo albero... potrebbero volerci alcuni istanti..."):
            # If user edited the Italian prompt, translate it back to English
            if st.session_state.generated_prompt != st.session_state.generated_prompt:
                prompt_to_use = translate_text(st.session_state.generated_prompt, "English")
            else:
                prompt_to_use = st.session_state.generated_prompt_english
            
            image_bytes = generate_tree_decoration(
                prompt_to_use,
                st.session_state.tree_image,
                st.session_state.ornament_images
            )

        if image_bytes:
            img = Image.open(BytesIO(image_bytes))
            st.success("🎉 Decorazione generata con successo!")
            st.image(img, caption="Il Tuo Albero di Natale Decorato dall'AI", use_container_width=True)

            # Save and provide download
            output_path = "albero_decorato.png"
            img.save(output_path)

            with open(output_path, "rb") as file:
                st.download_button(
                    label="💾 Scarica Albero Decorato",
                    data=file,
                    file_name="albero_natale_decorato_ai.png",
                    mime="image/png"
                )

st.divider()
st.markdown("---")
st.markdown('<p style="text-align: center; color: #666;">2025 Digital Dream Works · DecoVision AI Design System</p>', unsafe_allow_html=True)