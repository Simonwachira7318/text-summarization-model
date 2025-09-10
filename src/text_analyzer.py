"""
Text Analysis Module

This module provides various text analysis utilities including
readability metrics, keyword extraction, and text statistics.
"""

import re
import nltk
from collections import Counter
from typing import Dict, List, Tuple
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import seaborn as sns

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('taggers/averaged_perceptron_tagger')
except LookupError:
    nltk.download('averaged_perceptron_tagger')

from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk import pos_tag


class TextAnalyzer:
    """
    A comprehensive text analysis class for extracting insights from text.
    """
    
    def __init__(self, language: str = 'english'):
        """
        Initialize the text analyzer.
        
        Args:
            language (str): Language for analysis
        """
        self.language = language
        self.stop_words = set(stopwords.words(language))
    
    def basic_statistics(self, text: str) -> Dict[str, int]:
        """
        Calculate basic text statistics.
        
        Args:
            text (str): Input text to analyze
            
        Returns:
            Dict[str, int]: Dictionary containing basic statistics
        """
        sentences = sent_tokenize(text)
        words = word_tokenize(text.lower())
        words_no_punct = [word for word in words if word.isalnum()]
        
        return {
            "character_count": len(text),
            "character_count_no_spaces": len(text.replace(" ", "")),
            "word_count": len(words_no_punct),
            "sentence_count": len(sentences),
            "paragraph_count": len([p for p in text.split('\n\n') if p.strip()]),
            "avg_words_per_sentence": len(words_no_punct) / len(sentences) if sentences else 0,
            "avg_chars_per_word": sum(len(word) for word in words_no_punct) / len(words_no_punct) if words_no_punct else 0
        }
    
    def readability_metrics(self, text: str) -> Dict[str, float]:
        """
        Calculate readability metrics including Flesch Reading Ease and others.
        
        Args:
            text (str): Input text to analyze
            
        Returns:
            Dict[str, float]: Dictionary containing readability metrics
        """
        sentences = sent_tokenize(text)
        words = word_tokenize(text.lower())
        words = [word for word in words if word.isalnum()]
        
        if not sentences or not words:
            return {"error": "Insufficient text for analysis"}
        
        # Count syllables (simple approximation)
        def count_syllables(word):
            word = word.lower()
            vowels = "aeiouy"
            syllable_count = 0
            prev_char_was_vowel = False
            
            for char in word:
                if char in vowels:
                    if not prev_char_was_vowel:
                        syllable_count += 1
                    prev_char_was_vowel = True
                else:
                    prev_char_was_vowel = False
            
            # Handle silent 'e'
            if word.endswith('e') and syllable_count > 1:
                syllable_count -= 1
            
            return max(1, syllable_count)
        
        total_syllables = sum(count_syllables(word) for word in words)
        
        # Flesch Reading Ease
        flesch_ease = 206.835 - (1.015 * len(words) / len(sentences)) - (84.6 * total_syllables / len(words))
        
        # Flesch-Kincaid Grade Level
        flesch_kincaid = (0.39 * len(words) / len(sentences)) + (11.8 * total_syllables / len(words)) - 15.59
        
        return {
            "flesch_reading_ease": round(flesch_ease, 2),
            "flesch_kincaid_grade": round(flesch_kincaid, 2),
            "avg_sentence_length": round(len(words) / len(sentences), 2),
            "avg_syllables_per_word": round(total_syllables / len(words), 2)
        }
    
    def extract_keywords(self, text: str, num_keywords: int = 10) -> List[Tuple[str, float]]:
        """
        Extract keywords using TF-IDF.
        
        Args:
            text (str): Input text to analyze
            num_keywords (int): Number of keywords to extract
            
        Returns:
            List[Tuple[str, float]]: List of (keyword, score) tuples
        """
        # Preprocess text
        sentences = sent_tokenize(text)
        
        if len(sentences) < 2:
            # For short texts, use word frequency
            words = word_tokenize(text.lower())
            words = [word for word in words if word.isalnum() and word not in self.stop_words and len(word) > 2]
            word_freq = Counter(words)
            return word_freq.most_common(num_keywords)
        
        # Use TF-IDF for longer texts
        vectorizer = TfidfVectorizer(
            stop_words='english',
            max_features=1000,
            ngram_range=(1, 2),
            lowercase=True
        )
        
        try:
            tfidf_matrix = vectorizer.fit_transform(sentences)
            feature_names = vectorizer.get_feature_names_out()
            
            # Get average TF-IDF scores
            mean_scores = np.mean(tfidf_matrix.toarray(), axis=0)
            
            # Create keyword-score pairs
            keyword_scores = list(zip(feature_names, mean_scores))
            keyword_scores.sort(key=lambda x: x[1], reverse=True)
            
            return keyword_scores[:num_keywords]
            
        except Exception as e:
            print(f"TF-IDF extraction failed: {e}")
            # Fallback to word frequency
            words = word_tokenize(text.lower())
            words = [word for word in words if word.isalnum() and word not in self.stop_words and len(word) > 2]
            word_freq = Counter(words)
            return [(word, float(count)) for word, count in word_freq.most_common(num_keywords)]
    
    def pos_analysis(self, text: str) -> Dict[str, int]:
        """
        Analyze part-of-speech distribution in the text.
        
        Args:
            text (str): Input text to analyze
            
        Returns:
            Dict[str, int]: Dictionary containing POS counts
        """
        words = word_tokenize(text)
        pos_tags = pos_tag(words)
        
        # Simplify POS tags
        simplified_pos = []
        for word, pos in pos_tags:
            if pos.startswith('N'):
                simplified_pos.append('Noun')
            elif pos.startswith('V'):
                simplified_pos.append('Verb')
            elif pos.startswith('J'):
                simplified_pos.append('Adjective')
            elif pos.startswith('R'):
                simplified_pos.append('Adverb')
            elif pos in ['DT', 'PDT', 'WDT']:
                simplified_pos.append('Determiner')
            elif pos in ['IN', 'TO']:
                simplified_pos.append('Preposition')
            elif pos in ['CC']:
                simplified_pos.append('Conjunction')
            elif pos in ['PRP', 'PRP$', 'WP', 'WP$']:
                simplified_pos.append('Pronoun')
            else:
                simplified_pos.append('Other')
        
        return dict(Counter(simplified_pos))
    
    def sentiment_analysis_simple(self, text: str) -> Dict[str, any]:
        """
        Simple sentiment analysis based on word lists.
        
        Args:
            text (str): Input text to analyze
            
        Returns:
            Dict[str, any]: Dictionary containing sentiment analysis results
        """
        # Simple positive and negative word lists
        positive_words = {
            'good', 'great', 'excellent', 'amazing', 'wonderful', 'fantastic', 'awesome',
            'love', 'like', 'enjoy', 'happy', 'pleased', 'satisfied', 'perfect',
            'best', 'brilliant', 'outstanding', 'superb', 'magnificent', 'beautiful'
        }
        
        negative_words = {
            'bad', 'terrible', 'awful', 'horrible', 'disgusting', 'hate', 'dislike',
            'angry', 'sad', 'disappointed', 'frustrated', 'annoyed', 'upset',
            'worst', 'pathetic', 'useless', 'stupid', 'ridiculous', 'ugly'
        }
        
        words = word_tokenize(text.lower())
        words = [word for word in words if word.isalnum()]
        
        positive_count = sum(1 for word in words if word in positive_words)
        negative_count = sum(1 for word in words if word in negative_words)
        
        total_sentiment_words = positive_count + negative_count
        
        if total_sentiment_words == 0:
            sentiment = "Neutral"
            polarity = 0.0
        else:
            polarity = (positive_count - negative_count) / total_sentiment_words
            if polarity > 0.1:
                sentiment = "Positive"
            elif polarity < -0.1:
                sentiment = "Negative"
            else:
                sentiment = "Neutral"
        
        return {
            "sentiment": sentiment,
            "polarity": round(polarity, 3),
            "positive_words": positive_count,
            "negative_words": negative_count,
            "total_words": len(words)
        }
    
    def analyze_text(self, text: str) -> Dict[str, any]:
        """
        Comprehensive text analysis combining all methods.
        
        Args:
            text (str): Input text to analyze
            
        Returns:
            Dict[str, any]: Dictionary containing all analysis results
        """
        return {
            "basic_statistics": self.basic_statistics(text),
            "readability": self.readability_metrics(text),
            "keywords": self.extract_keywords(text),
            "pos_distribution": self.pos_analysis(text),
            "sentiment": self.sentiment_analysis_simple(text)
        }