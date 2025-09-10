"""
Abstractive Text Summarization Module

This module implements abstractive summarization using pre-trained transformer models
from Hugging Face, including BART, T5, and Pegasus models.
"""

from transformers import (
    AutoTokenizer, AutoModelForSeq2SeqLM,
    BartTokenizer, BartForConditionalGeneration,
    T5Tokenizer, T5ForConditionalGeneration,
    PegasusTokenizer, PegasusForConditionalGeneration,
    pipeline
)
import torch
from typing import Dict, List, Optional
import warnings
warnings.filterwarnings("ignore")


class AbstractiveSummarizer:
    """
    A comprehensive abstractive summarization class using transformer models.
    """
    
    def __init__(self, model_name: str = "facebook/bart-large-cnn"):
        """
        Initialize the abstractive summarizer with a pre-trained model.
        
        Args:
            model_name (str): Name of the pre-trained model to use
        """
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = None
        self.model = None
        self.summarizer = None
        
        # Load model
        self._load_model()
    
    def _load_model(self):
        """Load the specified model and tokenizer."""
        try:
            print(f"Loading model: {self.model_name}")
            
            # Use pipeline for easier handling
            self.summarizer = pipeline(
                "summarization",
                model=self.model_name,
                device=0 if self.device == "cuda" else -1,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
            )
            
            print(f"Model loaded successfully on {self.device}")
            
        except Exception as e:
            print(f"Error loading model {self.model_name}: {e}")
            # Fallback to a smaller model
            try:
                print("Falling back to distilbart-cnn-12-6...")
                self.model_name = "sshleifer/distilbart-cnn-12-6"
                self.summarizer = pipeline(
                    "summarization",
                    model=self.model_name,
                    device=0 if self.device == "cuda" else -1
                )
                print("Fallback model loaded successfully")
            except Exception as fallback_error:
                print(f"Fallback model also failed: {fallback_error}")
                self.summarizer = None
    
    def chunk_text(self, text: str, max_chunk_length: int = 1024) -> List[str]:
        """
        Split text into chunks that fit within model's token limit.
        
        Args:
            text (str): Input text to chunk
            max_chunk_length (int): Maximum tokens per chunk
            
        Returns:
            List[str]: List of text chunks
        """
        if not self.summarizer:
            return [text]
        
        # Simple sentence-based chunking
        sentences = text.split('. ')
        chunks = []
        current_chunk = ""
        
        for sentence in sentences:
            # Rough token estimation (1 token ≈ 4 characters)
            if len(current_chunk + sentence) * 0.25 < max_chunk_length:
                current_chunk += sentence + ". "
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = sentence + ". "
        
        if current_chunk:
            chunks.append(current_chunk.strip())
        
        return chunks if chunks else [text]
    
    def summarize_chunk(self, text: str, max_length: int = 150, 
                       min_length: int = 50) -> str:
        """
        Summarize a single chunk of text.
        
        Args:
            text (str): Text chunk to summarize
            max_length (int): Maximum length of summary
            min_length (int): Minimum length of summary
            
        Returns:
            str: Summary of the chunk
        """
        if not self.summarizer:
            return text[:max_length * 4]  # Rough fallback
        
        try:
            # Adjust lengths based on input length
            input_length = len(text.split())
            adjusted_max = min(max_length, input_length // 2)
            adjusted_min = min(min_length, adjusted_max // 2)
            
            result = self.summarizer(
                text,
                max_length=adjusted_max,
                min_length=adjusted_min,
                do_sample=False,
                truncation=True
            )
            
            return result[0]['summary_text']
            
        except Exception as e:
            print(f"Error summarizing chunk: {e}")
            # Return first few sentences as fallback
            sentences = text.split('. ')
            return '. '.join(sentences[:3]) + '.'
    
    def summarize(self, text: str, max_length: int = 150, 
                  min_length: int = 50, chunk_size: int = 1024) -> Dict[str, any]:
        """
        Main summarization method that handles long texts by chunking.
        
        Args:
            text (str): Input text to summarize
            max_length (int): Maximum length of final summary
            min_length (int): Minimum length of final summary
            chunk_size (int): Size of chunks for processing
            
        Returns:
            Dict[str, any]: Dictionary containing summary and metadata
        """
        if not text or len(text.strip()) == 0:
            return {"summary": "", "error": "Empty input text"}
        
        if not self.summarizer:
            return {"summary": "", "error": "Model not loaded"}
        
        try:
            # Handle short texts directly
            if len(text.split()) < 100:
                result = self.summarize_chunk(text, max_length, min_length)
                return {
                    "summary": result,
                    "model": self.model_name,
                    "original_length": len(text.split()),
                    "summary_length": len(result.split()),
                    "compression_ratio": len(result.split()) / len(text.split()),
                    "chunks_processed": 1
                }
            
            # Chunk long texts
            chunks = self.chunk_text(text, chunk_size)
            chunk_summaries = []
            
            for i, chunk in enumerate(chunks):
                print(f"Processing chunk {i+1}/{len(chunks)}")
                chunk_summary = self.summarize_chunk(
                    chunk, 
                    max_length=max_length // len(chunks) + 50,
                    min_length=max(20, min_length // len(chunks))
                )
                chunk_summaries.append(chunk_summary)
            
            # Combine chunk summaries
            combined_summary = ' '.join(chunk_summaries)
            
            # If combined summary is still too long, summarize it again
            if len(combined_summary.split()) > max_length:
                final_summary = self.summarize_chunk(
                    combined_summary, max_length, min_length
                )
            else:
                final_summary = combined_summary
            
            return {
                "summary": final_summary,
                "model": self.model_name,
                "original_length": len(text.split()),
                "summary_length": len(final_summary.split()),
                "compression_ratio": len(final_summary.split()) / len(text.split()),
                "chunks_processed": len(chunks)
            }
            
        except Exception as e:
            return {
                "summary": "",
                "model": self.model_name,
                "error": f"Summarization failed: {str(e)}"
            }
    
    def get_available_models(self) -> List[str]:
        """
        Get list of available pre-trained models for summarization.
        
        Returns:
            List[str]: List of model names
        """
        return [
            "facebook/bart-large-cnn",
            "sshleifer/distilbart-cnn-12-6",
            "t5-small",
            "t5-base",
            "google/pegasus-xsum",
            "google/pegasus-cnn_dailymail",
            "microsoft/DialoGPT-medium"
        ]
    
    def switch_model(self, model_name: str):
        """
        Switch to a different pre-trained model.
        
        Args:
            model_name (str): Name of the new model to load
        """
        self.model_name = model_name
        self.summarizer = None
        self._load_model()