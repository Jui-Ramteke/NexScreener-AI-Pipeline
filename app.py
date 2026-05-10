import streamlit as st
import pandas as pd
import pdfplumber
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import plotly.express as px

# ==========================================
# PAGE CONFIGURATION & ENTERPRISE CSS
# ==========================================
st.set_page_config(page_title="NexScreener AI", page_icon="🎯", layout="wide")

# Custom CSS for Premium Dark Mode UI
st.markdown("""
<style>
    .stApp { background-color: #0F172A; color: #F8FAFC; }
    [data-testid="stSidebar"] { background-color: #1E293B !important; }
    h1, h2, h3, h4, p, span { color: #F8FAFC !important; }
    [data-testid="stMetricValue"] { font-size: 2.2rem !important; color: #38BDF8 !important; font-weight: 700; }
    .stButton>button { background: linear-gradient(90deg, #0EA5E9 0%, #3B82F6 100%); color: white !important; font-weight: 600; border: none; width: 100%; }
    .streamlit-expanderHeader { color: #38BDF8 !important; background-color: #1E293B; border-radius: 6px; }
    div[data-testid="stAlert"] { background-color: #1E293B; border-left: 4px solid #38BDF8; }
    
    /* File uploader hover effect */
    [data-testid="stFileUploadDropzone"] { border: 2px dashed #334155; border-radius: 10px; background-color: #1E293B; }
    [data-testid="stFileUploadDropzone"]:hover { border-color: #38BDF8; }
</style>
""", unsafe_allow_html=True)

# ==========================================
# CORE NLP & PROCESSING FUNCTIONS
# ==========================================

@st.cache_data
def extract_text_from_pdf(file):
    text = ""
    try:
        with pdfplumber.open(file) as pdf:
            for page in pdf.pages:
                extracted = page.extract_text()
                if extracted: text += extracted
    except Exception as e:
        return ""
    return text

def clean_text(text):
    text = re.sub(r'http\S+\s*', ' ', text)
    text = re.sub(r'#\S+', ' ', text)
    text = re.sub(r'@\S+', '  ', text)
    text = re.sub('[%s]' % re.escape("""!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~"""), ' ', text)
    text = re.sub(r'[^\x00-\x7f]', r' ', text) 
    text = re.sub(r'\s+', ' ', text)
    return text.lower()

def analyze_skills(jd_text, resume_text):
    jd_words = set(clean_text(jd_text).split())
    resume_words = set(clean_text(resume_text).split())
    
    # Remove common English stop words
    stop_words = {'and', 'the', 'to', 'of', 'in', 'for', 'with', 'on', 'a', 'an', 'is', 'as', 'at', 'experience', 'skills', 'work', 'years', 'team', 'required'}
    jd_words = jd_words - stop_words
    
    matched = list(jd_words.intersection(resume_words))
    missing = list(jd_words.difference(resume_words))
    return matched, missing

# ==========================================
# SYSTEM INITIALIZATION & COMPACT SIDEBAR
# ==========================================
if 'screening_results' not in st.session_state:
    st.session_state.screening_results = None

with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3135/3135692.png", width=60)
    st.header("⚙️ ATS Configuration")
    
    with st.expander("📝 1. Input Job Description", expanded=True):
        jd_text = st.text_area("Paste JD Text:", height=150, placeholder="e.g. Python, SQL, Machine Learning, AWS, Docker...")
    
    with st.expander("🎛️ 2. Screening Parameters", expanded=True):
        threshold = st.slider("Shortlist Threshold (%)", min_value=0, max_value=100, value=40, step=5)
        st.caption("Candidates scoring below this will be rejected.")
    
    st.markdown("---")
    
    # Added a reset button to safely clear cache during testing
    if st.button("🔄 Reset System"):
        st.session_state.screening_results = None
        st.rerun()
        
    st.success("**Core Algorithms Active:**\n\n🔹 TF-IDF Vectorization\n🔹 Cosine Similarity\n🔹 Set Intersection")

# ==========================================
# MAIN DASHBOARD UI
# ==========================================
st.title("🎯 NexScreener AI Pipeline")
st.markdown("Automated Resume Intelligence & Ranking System")

# Tab Layout
tab1, tab2, tab3 = st.tabs(["🚀 Screening Engine", "📊 Analytics Dashboard", "👤 Candidate Profiles"])

# === TAB 1: SCREENING ENGINE ===
with tab1:
    uploaded_files = st.file_uploader("Upload Candidate Resumes (PDF)", type=["pdf"], accept_multiple_files=True)

    if st.button("Run AI Analysis") and jd_text and uploaded_files:
        with st.spinner('Running NLP Pipeline & Vectorization...'):
            results = []
            cleaned_jd = clean_text(jd_text)
            
            for file in uploaded_files:
                resume_text = extract_text_from_pdf(file)
                cleaned_resume = clean_text(resume_text)
                
                matched_kw, missing_kw = analyze_skills(jd_text, resume_text)
                
                if cleaned_resume.strip():
                    vectorizer = TfidfVectorizer().fit_transform([cleaned_jd, cleaned_resume])
                    vectors = vectorizer.toarray()
                    score = round(cosine_similarity(vectors)[0][1] * 100, 2)
                else:
                    score = 0.0
                
                if score >= threshold:
                    status = "🟢 Shortlisted"
                elif score >= (threshold - 10) and score < threshold:
                    status = "🟡 Review Later"
                else:
                    status = "🔴 Rejected"

                results.append({
                    "Candidate Name": file.name, 
                    "ATS Score": score,
                    "Status": status,
                    "Matched Skills Count": len(matched_kw), # <-- Synchronized column name
                    "Matched Details": matched_kw,
                    "Missing Details": missing_kw
                })
            
            # Sort results to create ranking
            df = pd.DataFrame(results).sort_values(by="ATS Score", ascending=False)
            df['Rank'] = range(1, len(df) + 1)
            st.session_state.screening_results = df
            st.success("Analysis Complete! Navigate to Analytics and Profiles tabs to view insights.")

    # Display Leaderboard
    if st.session_state.screening_results is not None:
        st.subheader("📋 Live Leaderboard")
        # Ensure these column names match EXACTLY what was appended to the results list above
        display_df = st.session_state.screening_results[['Rank', 'Candidate Name', 'ATS Score', 'Status', 'Matched Skills Count']]
        st.dataframe(display_df, use_container_width=True, hide_index=True)
        
        csv = st.session_state.screening_results.to_csv(index=False).encode('utf-8')
        st.download_button("📥 Download ATS Report (CSV)", data=csv, file_name="NexScreener_Report.csv", mime="text/csv")

# === TAB 2: ANALYTICS DASHBOARD ===
with tab2:
    if st.session_state.screening_results is not None:
        df = st.session_state.screening_results
        
        st.subheader("📈 Pipeline KPIs")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Resumes Processed", len(df))
        k2.metric("Candidates Shortlisted", len(df[df['Status'] == '🟢 Shortlisted']))
        k3.metric("Candidates Rejected", len(df[df['Status'] == '🔴 Rejected']))
        k4.metric("Average ATS Score", f"{round(df['ATS Score'].mean(), 1)}%")
        
        st.markdown("---")
        
        col_c1, col_c2 = st.columns(2)
        with col_c1:
            st.markdown("**Resume Score Distribution**")
            fig1 = px.histogram(df, x="ATS Score", nbins=10, color_discrete_sequence=['#38BDF8'])
            fig1.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font_color='#F8FAFC')
            st.plotly_chart(fig1, use_container_width=True)
            
        with col_c2:
            st.markdown("**Candidate Status Breakdown**")
            status_counts = df['Status'].value_counts().reset_index()
            status_counts.columns = ['Status', 'Count']
            
            color_map = {
                '🟢 Shortlisted': '#10B981', 
                '🟡 Review Later': '#F59E0B', 
                '🔴 Rejected': '#EF4444'
            }
            
            fig2 = px.pie(status_counts, values='Count', names='Status', color='Status', color_discrete_map=color_map)
            fig2.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font_color='#F8FAFC')
            st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("👈 Run the AI Analysis to generate dashboard analytics.")

# === TAB 3: CANDIDATE PROFILES ===
with tab3:
    if st.session_state.screening_results is not None:
        df = st.session_state.screening_results
        
        selected_candidate = st.selectbox("Select a Candidate to perform a Deep-Dive Review:", df['Candidate Name'].tolist())
        candidate_data = df[df['Candidate Name'] == selected_candidate].iloc[0]
        
        st.markdown(f"### {candidate_data['Candidate Name']}")
        st.markdown(f"**Current Status:** {candidate_data['Status']} | **Final Match Score:** {candidate_data['ATS Score']}%")
        st.progress(int(candidate_data['ATS Score']) / 100)
        
        st.markdown("---")
        c1, c2 = st.columns(2)
        with c1:
            st.success("✅ Detected Strengths (Matched Keywords)")
            if candidate_data['Matched Details']:
                for skill in candidate_data['Matched Details'][:15]: 
                    st.markdown(f"- {skill.capitalize()}")
            else:
                st.write("No matching skills found.")
                
        with c2:
            st.error("❌ Critical Gaps (Missing Keywords)")
            if candidate_data['Missing Details']:
                for skill in candidate_data['Missing Details'][:15]: 
                    st.markdown(f"- {skill.capitalize()}")
            else:
                st.write("No missing skills detected!")
    else:
        st.info("👈 Run the AI Analysis to view detailed candidate profiles.")