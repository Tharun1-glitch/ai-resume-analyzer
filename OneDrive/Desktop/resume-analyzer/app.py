import os
import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from google import genai
import time
from google.genai.errors import APIError


#------Page Config-------#
st.set_page_config(page_title="AI Resume Analyzer", page_icon=":page_facing_up:", layout="wide", initial_sidebar_state="expanded")
st.title(":page_facing_up: AI Resume Analyzer & Job Matcher")
st.write("Upload your resume and paste a job description to get an NLP score and AI feedback")

#------Sidebar For API Key-------#
with st.sidebar:
    st.header("Settings")
    try:
        default_key = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        default_key = ""
    api_key = st.text_input(
        "Gemini API Key",
        value=default_key,
        type="password",
        placeholder="Place your Key here", help="Your Key is only used for thos session and will not be stored"
    )
    st.caption("Need a key ? [Get a free key from Google AI Studio](https://google.com).")
    st.divider()
    st.markdown("How it works")
    st.markdown("1. Upload your resume in pdf format. \n2. Write down your job description. \n3. Click on Analyze Resume.")
#------Helper Functions----------#
def extract_text_from_pdf(uploaded_file):
    reader = PdfReader(uploaded_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
        return text.strip()
def calculate_nlp_score(resume_text, jd_text):
    documents = [resume_text, jd_text]
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(documents)
    score = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
    return round(score * 100,2)

def get_ai_feedback(resume_text, jd_text, key):
    client = genai.Client(api_key=key)
    prompt = f"""
    Act as an expert technical recruiter. Compare the following Resume aganist the Job Description.
    Provide a structured response with:
    1. **Missing Keywords**: Crucial Skills or tools in the JD that are missing from the resume.
    2. **Strengths**: 2-3 strong points that align well with the role.
    3. **Actionable Improvements**: 3 specific bullet-point rewrites or additions to boost the match.

    Job Description:
    {jd_text}

    Resume:
    {resume_text}
    """
    models_to_try = ["gemini-3.5-flash", "gemini3.5-flash-lite","gemini-3.8-flash","gemini-3.1-flash-lite"]
    error_details = []

    for model_name in models_to_try:
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                model = model_name,
                contents= prompt,
                )
                return response.text
            except APIError as e:
                error_details.append(f"{model_name} (try {attempt+1}): {e.code}")
                if e.code in(404, 429, 503):
                    time.sleep(2 * (attempt + 1))
                    continue
                return f"API Error ({e.code}): {e.message}"
            except Exception as general_err:
                return f"Unexpected error: {str(general_err)}"
            
    return ("*** AI Recruiter Feeedback is temporarily unavailable *** due to high" f"demand.\n\n**Debug info:**{', '.join(error_details)}")
#-----MAIN UI CONTENT------#

col1, col2 = st.columns(2, gap="large")
with col1:
    st.subheader("1. Upload Resume(PDF)")
    uploaded_resume = st.file_uploader("Choose a PDF File",type=["pdf"], label_visibility="collapsed")
    if uploaded_resume:
        st.success(f" Loaded successfully: **{uploaded_resume.name}**")
    else:
        st.info("Please upload the pdf that conatins selectable text.")
with col2:
    st.subheader("2. Job Description")
    job_description = st.text_area("2. Paste the Job Description.", height=90,label_visibility="collapsed", placeholder="Past the job requirements here...")

#-----Execution--------#
st.divider()
if st.button("Analyze Resume", type="primary", use_container_width=True):
    if not uploaded_resume or not job_description:
        st.warning("Please Upload a Resume PDF and paste a job description.")
    else:
        with st.spinner("Analyzing resume..."):
            resume_text = extract_text_from_pdf(uploaded_resume)
            if not resume_text:
                st.error("Could not extract text from this PDF, Make sure it is a scanned Image.")
            else:
                #1. NLP Score
                match_score = calculate_nlp_score(resume_text, job_description)
                st.divider()
                st.subheader(":bar_chart: NLP Keyword Match Score")
                st.metric(label="Similarity_score", value=f"{match_score}%")
                st.progress(min(int(match_score),100))

                #2. AI Feedback
                st.subheader("AI Recruiter Feedback")
                if not api_key:
                    st.info("Enter a Gemini API key in the sidebar to unlock AI Suggestions.")
                else:
                    try:
                        feedback= get_ai_feedback(resume_text, job_description, api_key)
                        st.markdown(feedback)
                    except Exception as e:
                        st.error(f"AI Analysis failed: {e}")
