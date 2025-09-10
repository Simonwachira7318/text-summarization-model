"""
Demonstration script for the AI Text Summarization tool.

This script shows how to use both extractive and abstractive summarization
methods programmatically.
"""

import os
import sys
from pathlib import Path

# Add src directory to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from extractive_summarizer import ExtractiveSummarizer
from abstractive_summarizer import AbstractiveSummarizer
from text_analyzer import TextAnalyzer
from utils import load_sample_texts, calculate_rouge_scores


def demonstrate_extractive_summarization():
    """Demonstrate extractive summarization methods."""
    print("=" * 60)
    print("EXTRACTIVE SUMMARIZATION DEMONSTRATION")
    print("=" * 60)
    
    # Load sample text
    sample_texts = load_sample_texts()
    text = sample_texts["technology"]
    
    print(f"Original text length: {len(text.split())} words")
    print(f"First 200 characters: {text[:200]}...")
    print()
    
    # Initialize extractive summarizer
    summarizer = ExtractiveSummarizer()
    
    # Test different methods
    methods = ["textrank", "tfidf", "lexrank", "lsa"]
    
    for method in methods:
        print(f"\n{method.upper()} SUMMARY:")
        print("-" * 40)
        
        result = summarizer.summarize(text, method=method, num_sentences=3)
        
        if "error" not in result:
            print(f"Summary: {result['summary']}")
            print(f"Compression ratio: {result['compression_ratio']:.1%}")
        else:
            print(f"Error: {result['error']}")


def demonstrate_abstractive_summarization():
    """Demonstrate abstractive summarization."""
    print("\n" + "=" * 60)
    print("ABSTRACTIVE SUMMARIZATION DEMONSTRATION")
    print("=" * 60)
    
    # Load sample text
    sample_texts = load_sample_texts()
    text = sample_texts["climate"]
    
    print(f"Original text length: {len(text.split())} words")
    print(f"First 200 characters: {text[:200]}...")
    print()
    
    try:
        # Initialize abstractive summarizer with a smaller model for demo
        print("Loading abstractive model...")
        summarizer = AbstractiveSummarizer("sshleifer/distilbart-cnn-12-6")
        
        print("Generating abstractive summary...")
        result = summarizer.summarize(text, max_length=100, min_length=30)
        
        if "error" not in result:
            print(f"\nABSTRACTIVE SUMMARY:")
            print("-" * 40)
            print(f"Model: {result['model']}")
            print(f"Summary: {result['summary']}")
            print(f"Compression ratio: {result['compression_ratio']:.1%}")
            print(f"Chunks processed: {result.get('chunks_processed', 1)}")
        else:
            print(f"Error: {result['error']}")
            
    except Exception as e:
        print(f"Abstractive summarization failed: {e}")
        print("This might be due to missing dependencies or insufficient resources.")


def demonstrate_text_analysis():
    """Demonstrate text analysis capabilities."""
    print("\n" + "=" * 60)
    print("TEXT ANALYSIS DEMONSTRATION")
    print("=" * 60)
    
    # Load sample text
    sample_texts = load_sample_texts()
    text = sample_texts["space"]
    
    print(f"Analyzing text: {text[:100]}...")
    print()
    
    # Initialize analyzer
    analyzer = TextAnalyzer()
    
    # Perform analysis
    analysis = analyzer.analyze_text(text)
    
    # Display results
    print("BASIC STATISTICS:")
    print("-" * 20)
    stats = analysis["basic_statistics"]
    for key, value in stats.items():
        if isinstance(value, float):
            print(f"{key.replace('_', ' ').title()}: {value:.2f}")
        else:
            print(f"{key.replace('_', ' ').title()}: {value}")
    
    print("\nREADABILITY METRICS:")
    print("-" * 20)
    readability = analysis["readability"]
    if "error" not in readability:
        for key, value in readability.items():
            print(f"{key.replace('_', ' ').title()}: {value}")
    else:
        print(f"Error: {readability['error']}")
    
    print("\nTOP KEYWORDS:")
    print("-" * 20)
    keywords = analysis["keywords"][:10]
    for i, (keyword, score) in enumerate(keywords, 1):
        print(f"{i:2d}. {keyword}: {score:.4f}")
    
    print("\nPART-OF-SPEECH DISTRIBUTION:")
    print("-" * 20)
    pos_dist = analysis["pos_distribution"]
    for pos, count in sorted(pos_dist.items(), key=lambda x: x[1], reverse=True):
        print(f"{pos}: {count}")
    
    print("\nSENTIMENT ANALYSIS:")
    print("-" * 20)
    sentiment = analysis["sentiment"]
    print(f"Overall Sentiment: {sentiment['sentiment']}")
    print(f"Polarity Score: {sentiment['polarity']:.3f}")
    print(f"Positive Words: {sentiment['positive_words']}")
    print(f"Negative Words: {sentiment['negative_words']}")


def compare_methods():
    """Compare different summarization methods."""
    print("\n" + "=" * 60)
    print("METHOD COMPARISON")
    print("=" * 60)
    
    # Load sample text
    sample_texts = load_sample_texts()
    text = sample_texts["technology"]
    
    print(f"Comparing summarization methods on technology article...")
    print(f"Original length: {len(text.split())} words")
    print()
    
    # Initialize summarizers
    extractive = ExtractiveSummarizer()
    
    # Compare extractive methods
    extractive_methods = ["textrank", "tfidf", "lexrank"]
    summaries = {}
    
    for method in extractive_methods:
        result = extractive.summarize(text, method=method, num_sentences=2)
        if "error" not in result:
            summaries[method] = result["summary"]
            print(f"{method.upper()}:")
            print(f"  Length: {result['summary_length']} words")
            print(f"  Compression: {result['compression_ratio']:.1%}")
            print(f"  Summary: {result['summary'][:100]}...")
            print()
    
    # Calculate similarity between summaries (simple word overlap)
    if len(summaries) >= 2:
        methods = list(summaries.keys())
        for i in range(len(methods)):
            for j in range(i + 1, len(methods)):
                method1, method2 = methods[i], methods[j]
                
                # Simple ROUGE-like calculation
                rouge_scores = calculate_rouge_scores(
                    summaries[method1], 
                    summaries[method2]
                )
                
                print(f"Similarity between {method1} and {method2}:")
                print(f"  ROUGE-1 F1: {rouge_scores['rouge1_f1']:.3f}")
                print(f"  ROUGE-2 F1: {rouge_scores['rouge2_f1']:.3f}")
                print()


def main():
    """Run all demonstrations."""
    print("AI TEXT SUMMARIZATION TOOL - DEMONSTRATION")
    print("=" * 60)
    print("This script demonstrates the capabilities of the text summarization tool.")
    print("It will show examples of extractive summarization, abstractive summarization,")
    print("text analysis, and method comparison.")
    print()
    
    try:
        # Run demonstrations
        demonstrate_extractive_summarization()
        demonstrate_text_analysis()
        compare_methods()
        
        # Try abstractive summarization (may fail if dependencies are missing)
        try:
            demonstrate_abstractive_summarization()
        except Exception as e:
            print(f"\nNote: Abstractive summarization demo skipped due to: {e}")
            print("This is normal if you haven't installed the transformers library.")
        
        print("\n" + "=" * 60)
        print("DEMONSTRATION COMPLETE")
        print("=" * 60)
        print("To run the web interface: streamlit run app.py")
        print("To use the CLI: python cli.py --help")
        
    except KeyboardInterrupt:
        print("\nDemonstration interrupted by user.")
    except Exception as e:
        print(f"\nError during demonstration: {e}")
        print("Please check that all dependencies are installed correctly.")


if __name__ == "__main__":
    main()