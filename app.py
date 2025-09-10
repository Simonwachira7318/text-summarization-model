"""
Streamlit Web Application for AI-Powered Text Summarization

This application provides a user-friendly interface for text summarization
using both extractive and abstractive methods.
"""

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import plotly.express as px
import plotly.graph_objects as go
from src.extractive_summarizer import ExtractiveSummarizer
from src.abstractive_summarizer import AbstractiveSummarizer
from src.text_analyzer import TextAnalyzer
from src.utils import load_sample_texts, calculate_rouge_scores, clean_text
import time
import io


# Configure Streamlit page
st.set_page_config(
    page_title="AI Text Summarizer",
    page_icon="📝",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #ff7f0e;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .summary-box {
        background-color: #e8f4fd;
        padding: 1.5rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_models():
    """Load and cache the summarization models."""
    extractive = ExtractiveSummarizer()
    abstractive = None  # Will be loaded on demand
    analyzer = TextAnalyzer()
    return extractive, abstractive, analyzer


def main():
    """Main application function."""
    
    # Header
    st.markdown('<h1 class="main-header">🤖 AI-Powered Text Summarization</h1>', 
                unsafe_allow_html=True)
    
    st.markdown("""
    Welcome to the AI Text Summarization tool! This application uses advanced machine learning 
    techniques to create concise summaries of long texts using both **extractive** and **abstractive** methods.
    """)
    
    # Load models
    extractive_summarizer, abstractive_summarizer, text_analyzer = load_models()
    
    # Sidebar configuration
    st.sidebar.header("⚙️ Configuration")
    
    # Summarization method selection
    method_type = st.sidebar.selectbox(
        "Choose Summarization Type:",
        ["Extractive", "Abstractive", "Both"]
    )
    
    # Extractive method options
    if method_type in ["Extractive", "Both"]:
        st.sidebar.subheader("Extractive Options")
        extractive_method = st.sidebar.selectbox(
            "Extractive Algorithm:",
            ["textrank", "tfidf", "lexrank", "lsa", "gensim"]
        )
        
        num_sentences = st.sidebar.slider(
            "Number of sentences:",
            min_value=1,
            max_value=10,
            value=3
        )
    
    # Abstractive method options
    if method_type in ["Abstractive", "Both"]:
        st.sidebar.subheader("Abstractive Options")
        
        model_options = [
            "facebook/bart-large-cnn",
            "sshleifer/distilbart-cnn-12-6",
            "t5-small",
            "google/pegasus-xsum"
        ]
        
        selected_model = st.sidebar.selectbox(
            "Model:",
            model_options
        )
        
        max_length = st.sidebar.slider(
            "Max summary length:",
            min_value=50,
            max_value=300,
            value=150
        )
        
        min_length = st.sidebar.slider(
            "Min summary length:",
            min_value=20,
            max_value=100,
            value=50
        )
    
    # Analysis options
    st.sidebar.subheader("Analysis Options")
    show_analysis = st.sidebar.checkbox("Show text analysis", value=True)
    show_wordcloud = st.sidebar.checkbox("Generate word cloud", value=True)
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown('<h2 class="sub-header">📄 Input Text</h2>', unsafe_allow_html=True)
        
        # Text input options
        input_method = st.radio(
            "Choose input method:",
            ["Type/Paste Text", "Upload File", "Use Sample Text"]
        )
        
        text_input = ""
        
        if input_method == "Type/Paste Text":
            text_input = st.text_area(
                "Enter your text here:",
                height=300,
                placeholder="Paste your long text here for summarization..."
            )
        
        elif input_method == "Upload File":
            uploaded_file = st.file_uploader(
                "Choose a text file",
                type=['txt', 'md']
            )
            
            if uploaded_file is not None:
                try:
                    text_input = str(uploaded_file.read(), "utf-8")
                    st.success(f"File uploaded successfully! ({len(text_input)} characters)")
                except Exception as e:
                    st.error(f"Error reading file: {e}")
        
        elif input_method == "Use Sample Text":
            sample_texts = load_sample_texts()
            selected_sample = st.selectbox(
                "Choose a sample text:",
                list(sample_texts.keys())
            )
            
            if selected_sample:
                text_input = sample_texts[selected_sample]
                st.info(f"Sample text loaded: {selected_sample}")
    
    with col2:
        st.markdown('<h2 class="sub-header">📊 Quick Stats</h2>', unsafe_allow_html=True)
        
        if text_input:
            # Quick statistics
            words = len(text_input.split())
            chars = len(text_input)
            sentences = len(text_input.split('.'))
            
            st.metric("Words", words)
            st.metric("Characters", chars)
            st.metric("Sentences", sentences)
            
            # Estimated reading time
            reading_time = max(1, words // 200)  # Average reading speed: 200 words/minute
            st.metric("Est. Reading Time", f"{reading_time} min")
    
    # Summarization section
    if text_input and len(text_input.strip()) > 0:
        st.markdown('<h2 class="sub-header">🎯 Summarization Results</h2>', 
                    unsafe_allow_html=True)
        
        if st.button("🚀 Generate Summary", type="primary"):
            
            # Clean the input text
            cleaned_text = clean_text(text_input)
            
            with st.spinner("Generating summary..."):
                
                # Extractive summarization
                if method_type in ["Extractive", "Both"]:
                    st.subheader("📋 Extractive Summary")
                    
                    start_time = time.time()
                    extractive_result = extractive_summarizer.summarize(
                        cleaned_text,
                        method=extractive_method,
                        num_sentences=num_sentences
                    )
                    extractive_time = time.time() - start_time
                    
                    if "error" not in extractive_result:
                        st.markdown(f"""
                        <div class="summary-box">
                            <strong>Method:</strong> {extractive_result['method']}<br>
                            <strong>Processing Time:</strong> {extractive_time:.2f} seconds<br><br>
                            <strong>Summary:</strong><br>
                            {extractive_result['summary']}
                        </div>
                        """, unsafe_allow_html=True)
                        
                        # Metrics
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Original Words", extractive_result['original_length'])
                        with col2:
                            st.metric("Summary Words", extractive_result['summary_length'])
                        with col3:
                            st.metric("Compression", f"{extractive_result['compression_ratio']:.1%}")
                    else:
                        st.error(f"Extractive summarization failed: {extractive_result['error']}")
                
                # Abstractive summarization
                if method_type in ["Abstractive", "Both"]:
                    st.subheader("🧠 Abstractive Summary")
                    
                    # Load abstractive model if not already loaded
                    if abstractive_summarizer is None:
                        with st.spinner(f"Loading {selected_model}..."):
                            abstractive_summarizer = AbstractiveSummarizer(selected_model)
                    elif abstractive_summarizer.model_name != selected_model:
                        with st.spinner(f"Switching to {selected_model}..."):
                            abstractive_summarizer.switch_model(selected_model)
                    
                    start_time = time.time()
                    abstractive_result = abstractive_summarizer.summarize(
                        cleaned_text,
                        max_length=max_length,
                        min_length=min_length
                    )
                    abstractive_time = time.time() - start_time
                    
                    if "error" not in abstractive_result:
                        st.markdown(f"""
                        <div class="summary-box">
                            <strong>Model:</strong> {abstractive_result['model']}<br>
                            <strong>Processing Time:</strong> {abstractive_time:.2f} seconds<br>
                            <strong>Chunks Processed:</strong> {abstractive_result.get('chunks_processed', 1)}<br><br>
                            <strong>Summary:</strong><br>
                            {abstractive_result['summary']}
                        </div>
                        """, unsafe_allow_html=True)
                        
                        # Metrics
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Original Words", abstractive_result['original_length'])
                        with col2:
                            st.metric("Summary Words", abstractive_result['summary_length'])
                        with col3:
                            st.metric("Compression", f"{abstractive_result['compression_ratio']:.1%}")
                    else:
                        st.error(f"Abstractive summarization failed: {abstractive_result['error']}")
                
                # Text Analysis
                if show_analysis:
                    st.markdown('<h2 class="sub-header">📈 Text Analysis</h2>', 
                                unsafe_allow_html=True)
                    
                    analysis_result = text_analyzer.analyze_text(cleaned_text)
                    
                    # Basic statistics
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.subheader("Basic Statistics")
                        stats = analysis_result['basic_statistics']
                        
                        metrics_df = pd.DataFrame([
                            {"Metric": "Characters", "Value": stats['character_count']},
                            {"Metric": "Words", "Value": stats['word_count']},
                            {"Metric": "Sentences", "Value": stats['sentence_count']},
                            {"Metric": "Paragraphs", "Value": stats['paragraph_count']},
                            {"Metric": "Avg Words/Sentence", "Value": f"{stats['avg_words_per_sentence']:.1f}"},
                            {"Metric": "Avg Chars/Word", "Value": f"{stats['avg_chars_per_word']:.1f}"}
                        ])
                        
                        st.dataframe(metrics_df, use_container_width=True)
                    
                    with col2:
                        st.subheader("Readability")
                        readability = analysis_result['readability']
                        
                        if 'error' not in readability:
                            st.metric("Flesch Reading Ease", f"{readability['flesch_reading_ease']:.1f}")
                            st.metric("Flesch-Kincaid Grade", f"{readability['flesch_kincaid_grade']:.1f}")
                            st.metric("Avg Sentence Length", f"{readability['avg_sentence_length']:.1f}")
                            st.metric("Avg Syllables/Word", f"{readability['avg_syllables_per_word']:.1f}")
                    
                    # Keywords
                    st.subheader("Top Keywords")
                    keywords = analysis_result['keywords']
                    if keywords:
                        keywords_df = pd.DataFrame(keywords, columns=['Keyword', 'Score'])
                        
                        fig = px.bar(
                            keywords_df.head(10),
                            x='Score',
                            y='Keyword',
                            orientation='h',
                            title="Top 10 Keywords by TF-IDF Score"
                        )
                        fig.update_layout(yaxis={'categoryorder': 'total ascending'})
                        st.plotly_chart(fig, use_container_width=True)
                    
                    # Part-of-speech distribution
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.subheader("Part-of-Speech Distribution")
                        pos_data = analysis_result['pos_distribution']
                        
                        if pos_data:
                            pos_df = pd.DataFrame(list(pos_data.items()), columns=['POS', 'Count'])
                            
                            fig = px.pie(
                                pos_df,
                                values='Count',
                                names='POS',
                                title="Part-of-Speech Distribution"
                            )
                            st.plotly_chart(fig, use_container_width=True)
                    
                    with col2:
                        st.subheader("Sentiment Analysis")
                        sentiment = analysis_result['sentiment']
                        
                        st.metric("Overall Sentiment", sentiment['sentiment'])
                        st.metric("Polarity Score", f"{sentiment['polarity']:.3f}")
                        
                        # Sentiment breakdown
                        sentiment_df = pd.DataFrame([
                            {"Type": "Positive Words", "Count": sentiment['positive_words']},
                            {"Type": "Negative Words", "Count": sentiment['negative_words']},
                            {"Type": "Neutral Words", "Count": sentiment['total_words'] - sentiment['positive_words'] - sentiment['negative_words']}
                        ])
                        
                        fig = px.bar(
                            sentiment_df,
                            x='Type',
                            y='Count',
                            title="Sentiment Word Distribution",
                            color='Type',
                            color_discrete_map={
                                'Positive Words': 'green',
                                'Negative Words': 'red',
                                'Neutral Words': 'gray'
                            }
                        )
                        st.plotly_chart(fig, use_container_width=True)
                
                # Word Cloud
                if show_wordcloud:
                    st.markdown('<h2 class="sub-header">☁️ Word Cloud</h2>', 
                                unsafe_allow_html=True)
                    
                    try:
                        wordcloud = WordCloud(
                            width=800,
                            height=400,
                            background_color='white',
                            colormap='viridis',
                            max_words=100
                        ).generate(cleaned_text)
                        
                        fig, ax = plt.subplots(figsize=(10, 5))
                        ax.imshow(wordcloud, interpolation='bilinear')
                        ax.axis('off')
                        st.pyplot(fig)
                        
                    except Exception as e:
                        st.error(f"Could not generate word cloud: {e}")
    
    else:
        st.info("👆 Please enter some text to get started!")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666;'>
        <p>Built with ❤️ using Streamlit, Transformers, and NLTK</p>
        <p>This tool demonstrates both extractive and abstractive summarization techniques.</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()