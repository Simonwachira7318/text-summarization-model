# AI-Powered Text Summarization Model

A comprehensive Python-based text summarization tool that implements both **extractive** and **abstractive** summarization techniques using state-of-the-art machine learning models and natural language processing libraries.

## 🎯 Project Overview

This project provides a complete text summarization solution with multiple interfaces:
- **Web Application**: User-friendly Streamlit interface
- **Command Line Interface**: For batch processing and automation
- **Python API**: For integration into other applications

## ✨ Features

### Summarization Methods
- **Extractive Summarization**: 
  - TextRank algorithm
  - TF-IDF scoring
  - LexRank algorithm
  - Latent Semantic Analysis (LSA)
  - Gensim TextRank implementation

- **Abstractive Summarization**:
  - BART (facebook/bart-large-cnn)
  - DistilBART (sshleifer/distilbart-cnn-12-6)
  - T5 models
  - Pegasus models

### Text Analysis
- Basic statistics (word count, sentence count, etc.)
- Readability metrics (Flesch Reading Ease, Flesch-Kincaid Grade)
- Keyword extraction using TF-IDF
- Part-of-speech analysis
- Simple sentiment analysis
- Word cloud generation

### Additional Features
- Support for long documents through intelligent chunking
- Multiple input methods (text input, file upload, sample texts)
- Comprehensive evaluation metrics
- Export results to JSON
- Responsive web interface with visualizations

## 🚀 Quick Start

### Installation

1. **Clone the repository**:
```bash
git clone <repository-url>
cd ai-text-summarization
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Download NLTK data** (automatic on first run):
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('averaged_perceptron_tagger')
```

### Running the Web Application

```bash
streamlit run app.py
```

The web interface will open in your browser at `http://localhost:8501`.

### Using the Command Line Interface

```bash
# Extractive summarization
python cli.py -f examples/sample_documents/technology_article.txt -m extractive -a textrank -n 3

# Abstractive summarization
python cli.py -t "Your text here" -m abstractive --model facebook/bart-large-cnn

# Both methods with analysis
python cli.py -f document.txt -m both -o results.json --analyze
```

### Python API Usage

```python
from src.extractive_summarizer import ExtractiveSummarizer
from src.abstractive_summarizer import AbstractiveSummarizer

# Extractive summarization
extractive = ExtractiveSummarizer()
result = extractive.summarize(text, method='textrank', num_sentences=3)
print(result['summary'])

# Abstractive summarization
abstractive = AbstractiveSummarizer('facebook/bart-large-cnn')
result = abstractive.summarize(text, max_length=150, min_length=50)
print(result['summary'])
```

## 📁 Project Structure

```
ai-text-summarization/
├── src/
│   ├── __init__.py
│   ├── extractive_summarizer.py    # Extractive summarization methods
│   ├── abstractive_summarizer.py   # Abstractive summarization using transformers
│   ├── text_analyzer.py           # Text analysis utilities
│   └── utils.py                   # Helper functions
├── examples/
│   ├── sample_documents/          # Sample texts for testing
│   └── demo.py                   # Demonstration script
├── app.py                        # Streamlit web application
├── cli.py                        # Command line interface
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

## 🔧 Configuration Options

### Extractive Summarization
- **Methods**: `textrank`, `tfidf`, `lexrank`, `lsa`, `gensim`
- **Number of sentences**: 1-10 (default: 3)
- **Language**: Currently supports English

### Abstractive Summarization
- **Models**: 
  - `facebook/bart-large-cnn` (recommended)
  - `sshleifer/distilbart-cnn-12-6` (faster, smaller)
  - `t5-small`, `t5-base`
  - `google/pegasus-xsum`
- **Max length**: 50-300 tokens (default: 150)
- **Min length**: 20-100 tokens (default: 50)

## 📊 Example Usage

### Web Interface
1. Open the Streamlit app
2. Choose your summarization method
3. Input text via typing, file upload, or sample selection
4. Configure parameters in the sidebar
5. Click "Generate Summary" to see results
6. View analysis and visualizations

### Command Line Examples

```bash
# Basic extractive summarization
python cli.py -f article.txt -m extractive

# Abstractive with specific model
python cli.py -t "Long text here..." -m abstractive --model sshleifer/distilbart-cnn-12-6

# Full analysis with both methods
python cli.py -f document.txt -m both --analyze -o results.json --verbose
```

## 🎯 Evaluation Metrics

The tool provides several metrics to evaluate summary quality:

- **Compression Ratio**: Percentage reduction in text length
- **ROUGE Scores**: Overlap-based evaluation metrics
- **Processing Time**: Time taken for summarization
- **Model Information**: Details about the method/model used

## 🔍 Text Analysis Features

- **Basic Statistics**: Character count, word count, sentence count, paragraph count
- **Readability**: Flesch Reading Ease, Flesch-Kincaid Grade Level
- **Keywords**: Top keywords extracted using TF-IDF
- **Part-of-Speech**: Distribution of grammatical categories
- **Sentiment**: Simple positive/negative/neutral classification
- **Visualizations**: Word clouds, charts, and graphs

## 🛠️ Technical Details

### Dependencies
- **Core**: `streamlit`, `transformers`, `torch`, `nltk`, `spacy`
- **ML Libraries**: `scikit-learn`, `gensim`, `sumy`
- **Visualization**: `matplotlib`, `seaborn`, `plotly`, `wordcloud`
- **Utilities**: `numpy`, `pandas`

### Model Requirements
- **CPU**: Minimum 4GB RAM for extractive methods
- **GPU**: Recommended for abstractive methods (8GB+ VRAM)
- **Storage**: 2-5GB for pre-trained models (downloaded automatically)

### Performance Considerations
- Extractive methods are faster and require less memory
- Abstractive methods provide higher quality but are computationally intensive
- Long documents are automatically chunked for processing
- Models are cached after first load

## 🚨 Troubleshooting

### Common Issues

1. **Model Loading Errors**:
   - Ensure sufficient RAM/VRAM
   - Try smaller models (distilbart-cnn-12-6)
   - Check internet connection for model downloads

2. **NLTK Data Missing**:
   ```python
   import nltk
   nltk.download('all')
   ```

3. **Memory Issues**:
   - Reduce max_length for abstractive summarization
   - Use extractive methods for very long documents
   - Close other applications to free memory

4. **Slow Performance**:
   - Use GPU if available
   - Try smaller/faster models
   - Reduce input text length

## 🔮 Future Enhancements

- [ ] Support for multiple languages
- [ ] Fine-tuning capabilities for domain-specific texts
- [ ] Integration with more advanced models (GPT-4, Claude)
- [ ] Batch processing for multiple documents
- [ ] API endpoint for web service deployment
- [ ] Advanced evaluation metrics (BERTScore, METEOR)
- [ ] Custom model training interface

## 📄 License

This project is open source and available under the MIT License.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit pull requests, report bugs, or suggest new features.

## 📞 Support

If you encounter any issues or have questions, please:
1. Check the troubleshooting section
2. Review the example usage
3. Open an issue on the repository

---

**Built with ❤️ using Python, Transformers, and Streamlit**