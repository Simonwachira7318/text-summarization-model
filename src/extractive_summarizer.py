"""
Extractive Text Summarization Module

This module implements extractive summarization techniques using various algorithms
including TF-IDF, TextRank, and frequency-based approaches.
"""

import nltk
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.text_rank import TextRankSummarizer
from sumy.summarizers.lex_rank import LexRankSummarizer
from sumy.summarizers.lsa import LsaSummarizer
from gensim.summarization import summarize as gensim_summarize
import re
from typing import List, Dict, Optional

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize, word_tokenize


class ExtractiveSummarizer:
    """
    A comprehensive extractive summarization class that implements multiple algorithms.
    """
    
    def __init__(self, language: str = 'english'):
        """
        Initialize the extractive summarizer.
        
        Args:
            language (str): Language for tokenization and stop words
        """
        self.language = language
        self.stop_words = set(stopwords.words(language))
        
    def preprocess_text(self, text: str) -> List[str]:
        """
        Preprocess text by cleaning and tokenizing into sentences.
        
        Args:
            text (str): Input text to preprocess
            
        Returns:
            List[str]: List of preprocessed sentences
        """
        # Clean text
        text = re.sub(r'\s+', ' ', text)  # Replace multiple spaces with single space
        text = re.sub(r'\n+', ' ', text)  # Replace newlines with spaces
        
        # Tokenize into sentences
        sentences = sent_tokenize(text)
        
        # Filter out very short sentences
        sentences = [sent for sent in sentences if len(sent.split()) > 3]
        
        return sentences
    
    def tfidf_summarize(self, text: str, num_sentences: int = 3) -> str:
        """
        Summarize text using TF-IDF scoring.
        
        Args:
            text (str): Input text to summarize
            num_sentences (int): Number of sentences in summary
            
        Returns:
            str: Extractive summary
        """
        sentences = self.preprocess_text(text)
        
        if len(sentences) <= num_sentences:
            return ' '.join(sentences)
        
        # Create TF-IDF vectors
        vectorizer = TfidfVectorizer(stop_words='english', lowercase=True)
        tfidf_matrix = vectorizer.fit_transform(sentences)
        
        # Calculate sentence scores based on average TF-IDF values
        sentence_scores = np.mean(tfidf_matrix.toarray(), axis=1)
        
        # Get top sentences
        top_indices = sentence_scores.argsort()[-num_sentences:][::-1]
        top_indices = sorted(top_indices)  # Maintain original order
        
        summary_sentences = [sentences[i] for i in top_indices]
        return ' '.join(summary_sentences)
    
    def textrank_summarize(self, text: str, num_sentences: int = 3) -> str:
        """
        Summarize text using TextRank algorithm.
        
        Args:
            text (str): Input text to summarize
            num_sentences (int): Number of sentences in summary
            
        Returns:
            str: Extractive summary
        """
        try:
            parser = PlaintextParser.from_string(text, Tokenizer(self.language))
            summarizer = TextRankSummarizer()
            summary = summarizer(parser.document, num_sentences)
            
            return ' '.join([str(sentence) for sentence in summary])
        except Exception as e:
            print(f"TextRank summarization failed: {e}")
            return self.tfidf_summarize(text, num_sentences)
    
    def lexrank_summarize(self, text: str, num_sentences: int = 3) -> str:
        """
        Summarize text using LexRank algorithm.
        
        Args:
            text (str): Input text to summarize
            num_sentences (int): Number of sentences in summary
            
        Returns:
            str: Extractive summary
        """
        try:
            parser = PlaintextParser.from_string(text, Tokenizer(self.language))
            summarizer = LexRankSummarizer()
            summary = summarizer(parser.document, num_sentences)
            
            return ' '.join([str(sentence) for sentence in summary])
        except Exception as e:
            print(f"LexRank summarization failed: {e}")
            return self.tfidf_summarize(text, num_sentences)
    
    def lsa_summarize(self, text: str, num_sentences: int = 3) -> str:
        """
        Summarize text using Latent Semantic Analysis (LSA).
        
        Args:
            text (str): Input text to summarize
            num_sentences (int): Number of sentences in summary
            
        Returns:
            str: Extractive summary
        """
        try:
            parser = PlaintextParser.from_string(text, Tokenizer(self.language))
            summarizer = LsaSummarizer()
            summary = summarizer(parser.document, num_sentences)
            
            return ' '.join([str(sentence) for sentence in summary])
        except Exception as e:
            print(f"LSA summarization failed: {e}")
            return self.tfidf_summarize(text, num_sentences)
    
    def gensim_summarize(self, text: str, ratio: float = 0.3) -> str:
        """
        Summarize text using Gensim's TextRank implementation.
        
        Args:
            text (str): Input text to summarize
            ratio (float): Ratio of sentences to keep (0.0 to 1.0)
            
        Returns:
            str: Extractive summary
        """
        try:
            # Gensim requires a minimum text length
            if len(text.split()) < 20:
                return text
            
            summary = gensim_summarize(text, ratio=ratio)
            return summary if summary else text
        except Exception as e:
            print(f"Gensim summarization failed: {e}")
            return self.tfidf_summarize(text, max(1, int(len(sent_tokenize(text)) * ratio)))
    
    def summarize(self, text: str, method: str = 'textrank', 
                  num_sentences: int = 3, ratio: float = 0.3) -> Dict[str, str]:
        """
        Main summarization method that supports multiple algorithms.
        
        Args:
            text (str): Input text to summarize
            method (str): Summarization method ('tfidf', 'textrank', 'lexrank', 'lsa', 'gensim')
            num_sentences (int): Number of sentences for sentence-based methods
            ratio (float): Ratio for ratio-based methods
            
        Returns:
            Dict[str, str]: Dictionary containing summary and metadata
        """
        if not text or len(text.strip()) == 0:
            return {"summary": "", "method": method, "error": "Empty input text"}
        
        try:
            if method == 'tfidf':
                summary = self.tfidf_summarize(text, num_sentences)
            elif method == 'textrank':
                summary = self.textrank_summarize(text, num_sentences)
            elif method == 'lexrank':
                summary = self.lexrank_summarize(text, num_sentences)
            elif method == 'lsa':
                summary = self.lsa_summarize(text, num_sentences)
            elif method == 'gensim':
                summary = self.gensim_summarize(text, ratio)
            else:
                summary = self.textrank_summarize(text, num_sentences)
                method = 'textrank'  # Default fallback
            
            return {
                "summary": summary,
                "method": method,
                "original_length": len(text.split()),
                "summary_length": len(summary.split()),
                "compression_ratio": len(summary.split()) / len(text.split()) if text else 0
            }
            
        except Exception as e:
            return {
                "summary": "",
                "method": method,
                "error": f"Summarization failed: {str(e)}"
            }