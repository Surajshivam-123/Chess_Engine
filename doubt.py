import base64
import json
import os
import re
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import graphviz
import requests
import streamlit as st

# ==============================================================================
# CONFIGURATION & SUPPORTED LANGUAGE MATRIX
# ==============================================================================
SARVAM_TTS_URL = "https://api.sarvam.ai/text-to-speech"
SARVAM_TRANSLATE_URL = "https://api.sarvam.ai/translate"

LANGUAGE_REGISTRY = {
    "English": {"code": "en-IN", "speaker": "simran"},
    "Hindi (हिन्दी)": {"code": "hi-IN", "speaker": "ritu"},
    "Bengali (বাংলা)": {"code": "bn-IN", "speaker": "roopa"},
    "Marathi (मराठी)": {"code": "mr-IN", "speaker": "soham"},
    "Tamil (தமிழ்)": {"code": "ta-IN", "speaker": "gokul"},
    "Telugu (తెలుగు)": {"code": "te-IN", "speaker": "kavitha"},
    "Gujarati (ગુજરાતી)": {"code": "gu-IN", "speaker": "pooja"},
    "Kannada (ಕನ್ನಡ)": {"code": "kn-IN", "speaker": "chaitra"},
    "Malayalam (മലയാളം)": {"code": "ml-IN", "speaker": "gokul"},
    "Punjabi (ਪੰਜਾਬੀ)": {"code": "pa-IN", "speaker": "anand"},
    "Odia (ଓଡ଼ିଆ)": {"code": "od-IN", "speaker": "simran"},
}

LOCALIZED_PROMPTS = {
    "en-IN": {
        "title": "🧭 Universal Bhasha Doubt Solver",
        "subtitle": "Any-to-Any Language Active Retrieval • Misconception Isolation • Voice Dictation",
        "prob_label": "1. Problem Statement / Question (Any Language)",
        "app_label": "2. Your Attempted Approach (Any Language)",
        "bar_label": "3. Where does your logic break down?",
        "btn_run": "🔍 Diagnose & Generate in Selected Output Language",
        "diag_header": "Step 2: Cross-Lingual Diagnostic Map & Voice Feedback",
        "voice_header": "🎙️ Sarvam AI Spoken Dictation",
        "map_a_header": "Student Thought Journey (With Identified Error)",
        "map_b_header": "Remediated Conceptual Scaffold",
        "checkpoint_header": "Step 3: Socratic Checkpoint",
        "submit_step": "Submit Checkpoint Response",
    },
    "hi-IN": {
        "title": "🧭 सर्वभाषा डाउट सॉल्वर (Universal Doubt Solver)",
        "subtitle": "किसी भी भाषा में पूछें • किसी भी भाषा में समझें • विचार-नक्शा और आवाज़",
        "prob_label": "1. प्रश्न / समस्या (किसी भी भाषा में)",
        "app_label": "2. आपका हल करने का प्रयास (किसी भी भाषा में)",
        "bar_label": "3. आपको क्या लगता है कि आपसे कहाँ गलती हुई?",
        "btn_run": "🔍 विश्लेषण करें और चुनी हुई भाषा में आउटपुट पाएं",
        "diag_header": "चरण 2: तुलनात्मक विचार-नक्शा और वॉयस डिक्टेशन",
        "voice_header": "🎙️ सर्वम AI वॉयस डिक्टेशन (ऑडियो स्पष्टीकरण)",
        "map_a_header": "आपकी सोच का क्रम (गलती के साथ)",
        "map_b_header": "सही वैचारिक मार्गदर्शन (सुधारित नक्शा)",
        "checkpoint_header": "चरण 3: अगला चिंतन कदम (Socratic Checkpoint)",
        "submit_step": "उत्तर सबमिट करें",
    },
}

DEMO_MATRIX = [
    {
        "name": "English Input ➡️ Hindi Output",
        "input_lang": "English",
        "output_lang": "Hindi (हिन्दी)",
        "problem": "A 2 kg block slides down a 5 m incline with a rough patch (friction coefficient μ = 0.2 over 3 m). At the bottom, it hits a spring (k = 400 N/m). Find maximum compression.",
        "approach": "Since the block only interacts with gravity and the spring, mechanical energy is conserved: m*g*h = 1/2*k*x^2.",
        "barrier": "My calculated compression is roughly 0.7 m, which is much higher than the answer key.",
    },
    {
        "name": "Hindi Input ➡️ Telugu Output",
        "input_lang": "Hindi (हिन्दी)",
        "output_lang": "Telugu (తెలుగు)",
        "problem": "एक घोड़ा 1.5 m/s^2 के त्वरण से गाड़ी को खींचता है। यदि गाड़ी का द्रव्यमान 200 kg है, तो गाड़ी पर लगने वाला कुल बल बताएं।",
        "approach": "न्यूटन के तीसरे नियम के अनुसार, यदि घोड़ा गाड़ी को F से खींचता है, तो गाड़ी भी घोड़े को -F से खींचती है। इसलिए F + (-F) = 0।",
        "barrier": "यदि दोनों बल बराबर और विपरीत हैं, तो गाड़ी कभी आगे कैसे बढ़ सकती है?",
    },
    {
        "name": "Gujarati Input ➡️ Marathi Output",
        "input_lang": "Gujarati (ગુજરાતી)",
        "output_lang": "Marathi (मराठी)",
        "problem": "એક કાર 50 મીટર ત્રિજ્યાના ગોળાકાર રસ્તા પર 20 m/s ની ઝડપે વળે છે. લપસતા અટકાવવા માટે ઘર્ષણ ગુણાંક શોધો.",
        "approach": "કાર પર બહારની તરફ કેન્દ્રત્યાગી બળ લાગે છે. મેં એન્જિન બળ અને કેન્દ્રત્યાગી બળને પાયથાગોરસથી ઉમેરીને ઘર્ષણ સાથે સરખાવ્યું.",
        "barrier": "ઘર્ષણ ગુણાંક અવાસ્તવિક રીતે ખૂબ મોટો આવે છે. ઘર્ષણ કઈ દિશામાં લાગે?",
    },
    {
        "name": "Bengali Input ➡️ Tamil Output",
        "input_lang": "Bengali (বাংলা)",
        "output_lang": "Tamil (தமிழ்)",
        "problem": "একটি ঘূর্ণায়মান স্কেটার হাত গুটিয়ে নিলে তার জড়তা ভ্রামক I_0 থেকে কমে I_0/3 হয়। গতিশক্তির অনুপাত কত?",
        "approach": "যেহেতু কোনো বাহ্যিক টর্ক নেই, তাই যান্ত্রিক গতিশক্তি সংরক্ষিত থাকবে: 1/2*I_0*w_0^2 = 1/2*I_f*w_f^2।",
        "barrier": "ভরবেগ সংরক্ষণের সাথে এই উত্তর মিলছে না কেন?",
    },
]

# ==============================================================================
# AUDIO & PHONETIC TEXT SANITIZATION
# ==============================================================================
def sanitize_latex_for_speech(text: str) -> str:
    """Cleans formulas and LaTeX for smooth Sarvam TTS delivery."""
    replacements = [
        (r"\\frac\{([^}]+)\}\{([^}]+)\}", r"\1 / \2"),
        (r"\\sqrt\{([^}]+)\}", r"root of \1"),
        (r"\^2", " squared"),
        (r"\^3", " cubed"),
        (r"_", " "),
        (r"\\Delta", "delta"),
        (r"\\theta", "theta"),
        (r"\\pi", "pi"),
        (r"\+", " plus "),
        (r"-(?!\w)", " minus "),
        (r"=", " equals "),
        (r"\*", " times "),
        (r"\$", ""),
    ]
    clean_text = text
    for pattern, replacement in replacements:
        clean_text = re.sub(pattern, replacement, clean_text)
    clean_text = re.sub(r"\\[a-zA-Z]+", "", clean_text)
    return re.sub(r"\s+", " ", clean_text).strip()


def query_sarvam_tts(
    text: str,
    api_key: str,
    language_code: str = "hi-IN",
    speaker: str = "ritu",
) -> Optional[bytes]:
    """Generates audio bytes via Sarvam AI bulbul:v3 endpoint."""
    if not api_key:
        return None

    cleaned_text = sanitize_latex_for_speech(text)
    payload = {
        "inputs": [cleaned_text[:500]],
        "target_language_code": language_code,
        "speaker": speaker,
        "model": "bulbul:v3",
    }
    headers = {
        "api-subscription-key": api_key,
        "Content-Type": "application/json",
    }

    try:
        response = requests.post(SARVAM_TTS_URL, json=payload, headers=headers, timeout=20)
        if response.status_code == 200:
            data = response.json()
            if "audios" in data and len(data["audios"]) > 0:
                return base64.b64decode(data["audios"][0])
        return None
    except requests.exceptions.RequestException:
        return None


def translate_with_sarvam(
    text: str,
    target_lang_code: str,
    api_key: str,
    source_lang_code: Optional[str] = None,
) -> str:
    """Translates text into the target language using Sarvam AI Translation API."""
    if not api_key or not text.strip():
        return text

    payload = {
        "input": text,
        "target_language_code": target_lang_code,
        "speaker_gender": "Female",
        "mode": "formal",
        "model": "mayura:v1",
    }
    if source_lang_code:
        payload["source_language_code"] = source_lang_code

    headers = {
        "api-subscription-key": api_key,
        "Content-Type": "application/json",
    }

    try:
        res = requests.post(SARVAM_TRANSLATE_URL, json=payload, headers=headers, timeout=15)
        if res.status_code == 200:
            return res.json().get("translated_text", text)
        return text
    except Exception:
        return text


# ==============================================================================
# GRAPHVIZ DUAL MAP GENERATORS
# ==============================================================================
def generate_student_thought_map(steps: List[str], error_step_idx: int) -> graphviz.Digraph:
    dot = graphviz.Digraph(comment="Student Path", format="png")
    dot.attr(rankdir="TB", bgcolor="transparent")
    dot.attr("node", shape="box", style="rounded,filled", fontname="Arial Unicode MS, Noto Sans, sans-serif", fontsize="10")

    for i, step in enumerate(steps):
        node_id = f"S{i+1}"
        if i == error_step_idx:
            dot.node(
                node_id,
                f"{step}\n[❌ ERROR / MISCONCEPTION]",
                fillcolor="#FFCDD2",
                color="#D32F2F",
                fontcolor="#B71C1C",
                penwidth="2.0",
            )
        elif i > error_step_idx:
            dot.node(
                node_id,
                f"{step}\n(Derailed)",
                fillcolor="#FFF3E0",
                color="#F57C00",
                fontcolor="#E65100",
            )
        else:
            dot.node(
                node_id,
                f"{step}\n(Valid)",
                fillcolor="#E8F5E9",
                color="#388E3C",
                fontcolor="#1B5E20",
            )
        if i > 0:
            dot.edge(f"S{i}", node_id, color="#757575")
    return dot


def generate_remediation_thought_map(
    valid_steps: List[str], pivot_point: str, remediated_steps: List[str]
) -> graphviz.Digraph:
    dot = graphviz.Digraph(comment="Remediated Path", format="png")
    dot.attr(rankdir="TB", bgcolor="transparent")
    dot.attr("node", shape="box", style="rounded,filled", fontname="Arial Unicode MS, Noto Sans, sans-serif", fontsize="10")

    last_node = ""
    for i, step in enumerate(valid_steps):
        node_id = f"R{i+1}"
        dot.node(
            node_id,
            f"{step}\n(Sound Premise)",
            fillcolor="#E8F5E9",
            color="#388E3C",
            fontcolor="#1B5E20",
        )
        if i > 0:
            dot.edge(last_node, node_id, color="#388E3C")
        last_node = node_id

    pivot_id = "PIVOT"
    dot.node(
        pivot_id,
        f"🎯 Breakthrough Pivot:\n{pivot_point}",
        fillcolor="#E1F5FE",
        color="#0288D1",
        fontcolor="#01579B",
        penwidth="2.2",
    )
    if last_node:
        dot.edge(last_node, pivot_id, label="Re-evaluate", color="#0288D1")

    prev_fix = pivot_id
    for j, step in enumerate(remediated_steps):
        rem_id = f"FIX_{j+1}"
        dot.node(
            rem_id,
            f"{step}\n(Target Model)",
            fillcolor="#C8E6C9",
            color="#2E7D32",
            fontcolor="#1B5E20",
            penwidth="1.8",
        )
        dot.edge(prev_fix, rem_id, color="#2E7D32")
        prev_fix = rem_id
    return dot


# ==============================================================================
# CROSS-LINGUAL DIAGNOSTIC CORE
# ==============================================================================
def diagnose_conceptual_fault(
    problem: str,
    approach: str,
    barrier: str,
    target_lang_code: str,
    api_key: str,
) -> Dict[str, Any]:
    """Diagnoses the conceptual error and transforms outputs into target language."""
    text_corpus = (problem + " " + approach + " " + barrier).lower()

    # Case 1: Work-Energy & Dissipation
    if any(k in text_corpus for k in ["rough", "friction", "घर्षण", "స్ప్రింగ్", "ঘর্ষণ", "ખરબચડી"]):
        base_diagnosis = {
            "concept": "Work-Energy Theorem",
            "misconception": "Neglected Non-Conservative Dissipative Work in Energy Conservation",
            "student_steps": [
                "Identified initial height h and spring contact",
                "Assumed total mechanical energy is conserved throughout the entire trajectory",
                "Equated potential energy m*g*h directly to spring compression without subtracting friction work",
                "Calculated an excessive spring compression",
            ],
            "error_idx": 1,
            "pivot": "Distinguish between conservative gravity forces and non-conservative friction dissipation.",
            "remediated_steps": [
                "Draw a Free Body Diagram isolating the rough contact patch",
                "Calculate work done by friction: W_f = -μ * m * g * d",
                "Apply Work-Energy Theorem: E_initial + W_friction = E_final",
                "Solve for spring compression using remaining kinetic energy",
            ],
            "spoken_script": (
                "You had a great initial intuition that potential energy converts to spring energy. "
                "However, look closely at step two in your thought map. You assumed mechanical energy is strictly conserved. "
                "Because the track has friction, it does negative work, converting mechanical energy into heat. "
                "Look at the blue pivot in the remediation map: subtract the work done by friction before equating to spring energy. "
                "How much mechanical energy is left when the block reaches the spring?"
            ),
            "socratic_question": "Write the expression for the energy lost as heat over the rough patch. Is it added or subtracted from initial energy?",
        }

    # Case 2: Newton's Third Law (Action-Reaction)
    elif any(k in text_corpus for k in ["horse", "cart", "घोड़ा", "گاڑی", "गाडी", "ঘোড়া"]):
        base_diagnosis = {
            "concept": "Newton's Third Law",
            "misconception": "Applying Action-Reaction Pairs to a Single Free-Body Diagram",
            "student_steps": [
                "Identified forward force F exerted by horse on cart",
                "Identified backward reaction force -F exerted by cart on horse",
                "Summed both forces on the cart to conclude net force = 0",
                "Concluded the cart cannot accelerate",
            ],
            "error_idx": 2,
            "pivot": "Action and reaction forces act on distinct bodies and never cancel each other out on one object.",
            "remediated_steps": [
                "Isolate the cart exclusively in its own Free Body Diagram",
                "Identify external forward forces acting solely on the cart",
                "Apply Newton's Second Law: Net Force = mass of cart times acceleration",
            ],
            "spoken_script": (
                "You rightly remembered that action and reaction forces are equal and opposite. "
                "However, look at step three in your flowchart. You added the force on the horse to the force on the cart. "
                "Action and reaction forces act on different objects, so they do not cancel out. "
                "Look at the green remediation map: isolate only the cart. What external force pulls the cart forward?"
            ),
            "socratic_question": "If you isolate only the cart, what is the horizontal forward force pulling on it?",
        }

    # Case 3: Circular Motion
    else:
        base_diagnosis = {
            "concept": "Circular Motion Dynamics",
            "misconception": "Treating Centrifugal Pseudo-Force as an Applied Real Force in Inertial Frame",
            "student_steps": [
                "Identified car moving along circular curve of radius R at velocity v",
                "Introduced an outward centrifugal force acting on the vehicle",
                "Combined drive force and centrifugal force against friction",
                "Arrived at an unrealistically high friction coefficient",
            ],
            "error_idx": 1,
            "pivot": "Analyze the car from the ground frame, where inward static friction provides the necessary centripetal acceleration.",
            "remediated_steps": [
                "Observe the car from the ground inertial frame",
                "Recognize that inward static friction supplies centripetal acceleration: f_s = m*v^2 / R",
                "Apply slipping threshold condition: f_s <= μ_s * m * g",
            ],
            "spoken_script": (
                "You clearly understand circular kinematics. But look at step two in your thought map: you treated centrifugal force as a real physical force in the ground frame. "
                "From the road's perspective, inward static friction must provide the centripetal acceleration. "
                "Look at the remediation map and equate static friction directly to m times v squared over R."
            ),
            "socratic_question": "From an observer on the road, what direction must net friction point to make the car turn?",
        }

    # If target is English, return directly
    if target_lang_code == "en-IN" or not api_key:
        return base_diagnosis

    # Translate thought map nodes and dictation script via Sarvam Translation API
    translated_student_steps = [
        translate_with_sarvam(s, target_lang_code, api_key, "en-IN")
        for s in base_diagnosis["student_steps"]
    ]
    translated_pivot = translate_with_sarvam(base_diagnosis["pivot"], target_lang_code, api_key, "en-IN")
    translated_rem_steps = [
        translate_with_sarvam(s, target_lang_code, api_key, "en-IN")
        for s in base_diagnosis["remediated_steps"]
    ]
    translated_script = translate_with_sarvam(base_diagnosis["spoken_script"], target_lang_code, api_key, "en-IN")
    translated_question = translate_with_sarvam(base_diagnosis["socratic_question"], target_lang_code, api_key, "en-IN")

    return {
        "concept": base_diagnosis["concept"],
        "misconception": base_diagnosis["misconception"],
        "student_steps": translated_student_steps,
        "error_idx": base_diagnosis["error_idx"],
        "pivot": translated_pivot,
        "remediated_steps": translated_rem_steps,
        "spoken_script": translated_script,
        "socratic_question": translated_question,
    }


# ==============================================================================
# STREAMLIT UI CONTROLLER
# ==============================================================================
def main():
    st.set_page_config(
        page_title="Universal Bhasha Doubt Solver",
        page_icon="🧭",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    if "profile" not in st.session_state:
        st.session_state.profile = {"id": "STUDENT_001", "solved": 0}
    if "current_diag" not in st.session_state:
        st.session_state.current_diag = None
    if "current_audio" not in st.session_state:
        st.session_state.current_audio = None
    if "input_prob" not in st.session_state:
        st.session_state.input_prob = ""
    if "input_app" not in st.session_state:
        st.session_state.input_app = ""
    if "input_bar" not in st.session_state:
        st.session_state.input_bar = ""

    # --------------------------------------------------------------------------
    # SIDEBAR: ANY-TO-ANY LANGUAGE CONTROLS
    # --------------------------------------------------------------------------
    with st.sidebar:
        st.title("🌐 Language Matrix")
        st.caption("Decoupled Input & Output Languages")

        input_lang = st.selectbox(
            "Input Language (What student types):",
            options=list(LANGUAGE_REGISTRY.keys()),
            index=0,
        )

        output_lang = st.selectbox(
            "Target Output Language (Voice & Thought Maps):",
            options=list(LANGUAGE_REGISTRY.keys()),
            index=1,  # Default to Hindi
        )
        target_cfg = LANGUAGE_REGISTRY[output_lang]

        st.divider()

        st.subheader("🔑 Sarvam AI API")
        api_key = st.text_input(
            "API Subscription Key",
            type="password",
            value=os.getenv("SARVAM_API_KEY", ""),
            help="Used for translation and speech dictation.",
        )

        st.divider()
        st.markdown(f"**Target Speaker:** `{target_cfg['speaker']}` (`bulbul:v3`)")
        st.markdown(f"**Target Code:** `{target_cfg['code']}`")

    # --------------------------------------------------------------------------
    # MAIN HEADER
    # --------------------------------------------------------------------------
    st.title("🧭 Universal Bhasha Doubt Solver")
    st.markdown(
        f"Input in **{input_lang}** ➡️ Real-time Conceptual Map & Voice Narration in **{output_lang}**."
    )

    # --------------------------------------------------------------------------
    # 1-CLICK CROSS-LINGUAL DEMOS
    # --------------------------------------------------------------------------
    st.subheader("⚡ 1-Click Cross-Lingual Demos")
    demo_cols = st.columns(len(DEMO_MATRIX))

    for col, demo in zip(demo_cols, DEMO_MATRIX):
        with col:
            if st.button(demo["name"], use_container_width=True):
                st.session_state.input_prob = demo["problem"]
                st.session_state.input_app = demo["approach"]
                st.session_state.input_bar = demo["barrier"]

                with st.spinner(f"Translating & diagnosing in {output_lang}..."):
                    diag = diagnose_conceptual_fault(
                        demo["problem"],
                        demo["approach"],
                        demo["barrier"],
                        target_cfg["code"],
                        api_key,
                    )
                    st.session_state.current_diag = diag
                    st.session_state.profile["solved"] += 1

                    if api_key.strip():
                        audio = query_sarvam_tts(
                            diag["spoken_script"],
                            api_key.strip(),
                            target_cfg["code"],
                            target_cfg["speaker"],
                        )
                        st.session_state.current_audio = audio
                    else:
                        st.session_state.current_audio = None

    st.divider()

    # --------------------------------------------------------------------------
    # DYNAMIC MULTILINGUAL INPUT FORM
    # --------------------------------------------------------------------------
    with st.expander("✏️ Type Your Doubt in Any Language", expanded=True):
        problem_input = st.text_area(
            f"1. Problem Statement / Question ({input_lang})",
            value=st.session_state.input_prob,
            height=110,
        )
        c1, c2 = st.columns(2)
        with c1:
            approach_input = st.text_area(
                f"2. How you tried to solve it ({input_lang})",
                value=st.session_state.input_app,
                height=110,
            )
        with c2:
            barrier_input = st.text_area(
                f"3. Where you feel stuck ({input_lang})",
                value=st.session_state.input_bar,
                height=110,
            )

        if st.button(f"🔍 Diagnose in {output_lang}", type="primary", use_container_width=True):
            if not problem_input.strip() or not approach_input.strip():
                st.warning("Please provide both the problem and your attempted approach.")
            else:
                st.session_state.input_prob = problem_input
                st.session_state.input_app = approach_input
                st.session_state.input_bar = barrier_input

                with st.spinner(f"Analyzing thought process and scaffolding in {output_lang}..."):
                    diag = diagnose_conceptual_fault(
                        problem_input,
                        approach_input,
                        barrier_input,
                        target_cfg["code"],
                        api_key,
                    )
                    st.session_state.current_diag = diag
                    st.session_state.profile["solved"] += 1

                    if api_key.strip():
                        audio = query_sarvam_tts(
                            diag["spoken_script"],
                            api_key.strip(),
                            target_cfg["code"],
                            target_cfg["speaker"],
                        )
                        st.session_state.current_audio = audio
                    else:
                        st.session_state.current_audio = None

    # --------------------------------------------------------------------------
    # OUTPUT: VOICE FEEDBACK & DUAL THOUGHT MAPS
    # --------------------------------------------------------------------------
    if st.session_state.current_diag:
        diag = st.session_state.current_diag
        st.divider()

        st.subheader(f"Step 2: Mental Model Diagnosis ({output_lang})")

        # Audio Player
        st.markdown(f"#### 🎙️ Sarvam AI Audio Explanation ({output_lang})")
        if st.session_state.current_audio:
            st.audio(st.session_state.current_audio, format="audio/wav")
        else:
            if not api_key.strip():
                st.info("💡 Add your Sarvam API Key in the sidebar to activate multilingual audio.")
            else:
                st.warning("Audio generation returned empty. Check terminal logs.")

        with st.expander("📝 View Spoken Narration Script"):
            st.write(diag["spoken_script"])

        # Comparative Thought Maps
        st.markdown(f"#### 🗺️ Comparative Thought Maps ({output_lang})")
        m_col1, m_col2 = st.columns(2)

        with m_col1:
            st.markdown(f"**Student Reasoning Path ({output_lang})**")
            st_map = generate_student_thought_map(diag["student_steps"], diag["error_idx"])
            st.graphviz_chart(st_map, use_container_width=True)

        with m_col2:
            st.markdown(f"**Target Remediated Path ({output_lang})**")
            rem_map = generate_remediation_thought_map(
                diag["student_steps"][: diag["error_idx"]],
                diag["pivot"],
                diag["remediated_steps"],
            )
            st.graphviz_chart(rem_map, use_container_width=True)

        # Socratic Hand-off
        st.subheader("Step 3: Next Step Checkpoint")
        st.success(f"**{diag['socratic_question']}**")

        with st.form("checkpoint_form"):
            user_step = st.text_input("Your Response / Next Mathematical Step:")
            if st.form_submit_button("Submit Response"):
                if user_step.strip():
                    st.balloons()
                    st.success("Great job re-evaluating! You're ready for the next calculation.")
                else:
                    st.error("Please enter a response.")


if __name__ == "__main__":
    main()