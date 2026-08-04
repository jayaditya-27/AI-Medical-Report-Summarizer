import streamlit as st
import requests
import uuid

API_URL = "http://localhost:8000"

st.set_page_config(
    page_title="Symptom Triage Assistant",
    page_icon="⚕",
    layout="centered",
)

st.markdown("""
<style>
.urgency-HIGH {
    background: #FCEBEB; color: #A32D2D;
    padding: 10px 16px; border-radius: 8px;
    border-left: 4px solid #A32D2D;
    font-weight: 500; margin: 8px 0;
}
.urgency-MEDIUM {
    background: #FAEEDA; color: #633806;
    padding: 10px 16px; border-radius: 8px;
    border-left: 4px solid #854F0B;
    font-weight: 500; margin: 8px 0;
}
.urgency-LOW {
    background: #EAF3DE; color: #27500A;
    padding: 10px 16px; border-radius: 8px;
    border-left: 4px solid #3B6D11;
    font-weight: 500; margin: 8px 0;
}
.urgency-SAFETY {
    background: #EEEDFE; color: #3C3489;
    padding: 10px 16px; border-radius: 8px;
    border-left: 4px solid #534AB7;
    font-weight: 500; margin: 8px 0;
}
.disclaimer {
    font-size: 12px; color: #888; margin-top: 8px;
    border-top: 1px solid #eee; padding-top: 8px;
}
</style>
""", unsafe_allow_html=True)

st.title("Symptom Triage Assistant")
st.caption("Describe your symptoms in English or Telugu · This is NOT a substitute for medical advice")

col1, col2 = st.columns([3, 1])
with col2:
    if st.button("New chat", use_container_width=True):
        for key in ["session_id", "messages", "started"]:
            if key in st.session_state:
                del st.session_state[key]
        st.rerun()

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []
if "started" not in st.session_state:
    try:
        res = requests.post(f"{API_URL}/start", json={"language": "en"}, timeout=5)
        if res.status_code == 200:
            data = res.json()
            st.session_state.session_id = data["session_id"]
            st.session_state.messages.append({
                "role": "assistant",
                "content": data["response"],
                "urgency": None,
            })
    except Exception:
        st.session_state.messages.append({
            "role": "assistant",
            "content": "Hello! Please describe your symptoms in English or Telugu. I'll help assess urgency.",
            "urgency": None,
        })
    st.session_state.started = True

URGENCY_LABEL = {
    "HIGH": "EMERGENCY — Call 108 immediately",
    "MEDIUM": "Moderate — See a doctor today",
    "LOW": "Low — Monitor at home",
    "SAFETY": "Support needed — Please call helpline",
}

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg.get("urgency"):
            label = URGENCY_LABEL.get(msg["urgency"], msg["urgency"])
            st.markdown(
                f'<div class="urgency-{msg["urgency"]}">Urgency: {label}</div>',
                unsafe_allow_html=True,
            )

if prompt := st.chat_input("Describe your symptoms..."):
    st.session_state.messages.append({"role": "user", "content": prompt, "urgency": None})
    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Analyzing..."):
            try:
                res = requests.post(
                    f"{API_URL}/chat",
                    json={"session_id": st.session_state.session_id, "message": prompt},
                    timeout=10,
                )
                data = res.json()
                response = data.get("response", "Sorry, I could not process that.")
                urgency = data.get("urgency")
                confidence = data.get("confidence")
            except requests.exceptions.ConnectionError:
                response = "Cannot connect to the backend server. Make sure it is running on port 8000."
                urgency = None
                confidence = None
            except Exception as e:
                response = f"An error occurred: {str(e)}"
                urgency = None
                confidence = None

        st.write(response)
        if urgency:
            label = URGENCY_LABEL.get(urgency, urgency)
            conf_text = f" ({int(confidence * 100)}% confidence)" if confidence else ""
            st.markdown(
                f'<div class="urgency-{urgency}">Urgency: {label}{conf_text}</div>',
                unsafe_allow_html=True,
            )
        st.markdown(
            '<div class="disclaimer">This is NOT medical advice. Always consult a qualified doctor.</div>',
            unsafe_allow_html=True,
        )

    st.session_state.messages.append({
        "role": "assistant",
        "content": response,
        "urgency": urgency,
    })