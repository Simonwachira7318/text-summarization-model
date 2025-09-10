"""
Command Line Interface for AI Text Summarization

This script provides a command-line interface for the text summarization tool.
"""

import argparse
import sys
import os
from pathlib import Path
from src.extractive_summarizer import ExtractiveSummarizer
from src.abstractive_summarizer import AbstractiveSummarizer
from src.text_analyzer import TextAnalyzer
from src.utils import read_text_file, clean_text, save_summary, format_summary_output


def main():
    """Main CLI function."""
    parser = argparse.ArgumentParser(
        description="AI-Powered Text Summarization Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python cli.py -f document.txt -m extractive -a textrank -n 3
  python cli.py -t "Your text here" -m abstractive --model facebook/bart-large-cnn
  python cli.py -f article.txt -m both -o summary.json --analyze
        """
    )
    
    # Input options
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "-f", "--file",
        type=str,
        help="Path to input text file"
    )
    input_group.add_argument(
        "-t", "--text",
        type=str,
        help="Input text as string"
    )
    
    # Summarization method
    parser.add_argument(
        "-m", "--method",
        choices=["extractive", "abstractive", "both"],
        default="extractive",
        help="Summarization method (default: extractive)"
    )
    
    # Extractive options
    parser.add_argument(
        "-a", "--algorithm",
        choices=["textrank", "tfidf", "lexrank", "lsa", "gensim"],
        default="textrank",
        help="Extractive algorithm (default: textrank)"
    )
    parser.add_argument(
        "-n", "--num-sentences",
        type=int,
        default=3,
        help="Number of sentences for extractive summary (default: 3)"
    )
    
    # Abstractive options
    parser.add_argument(
        "--model",
        type=str,
        default="facebook/bart-large-cnn",
        help="Model for abstractive summarization (default: facebook/bart-large-cnn)"
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=150,
        help="Maximum length for abstractive summary (default: 150)"
    )
    parser.add_argument(
        "--min-length",
        type=int,
        default=50,
        help="Minimum length for abstractive summary (default: 50)"
    )
    
    # Output options
    parser.add_argument(
        "-o", "--output",
        type=str,
        help="Output file path (JSON format)"
    )
    parser.add_argument(
        "--analyze",
        action="store_true",
        help="Include text analysis in output"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Verbose output"
    )
    
    args = parser.parse_args()
    
    # Read input text
    try:
        if args.file:
            if not os.path.exists(args.file):
                print(f"Error: File '{args.file}' not found.")
                sys.exit(1)
            text = read_text_file(args.file)
            if args.verbose:
                print(f"Loaded text from: {args.file}")
        else:
            text = args.text
        
        # Clean text
        text = clean_text(text)
        
        if not text or len(text.strip()) == 0:
            print("Error: No text to summarize.")
            sys.exit(1)
        
        if args.verbose:
            print(f"Text length: {len(text.split())} words")
        
    except Exception as e:
        print(f"Error reading input: {e}")
        sys.exit(1)
    
    # Initialize results dictionary
    results = {
        "input_source": args.file if args.file else "command_line",
        "original_text_length": len(text.split()),
        "summaries": {}
    }
    
    # Extractive summarization
    if args.method in ["extractive", "both"]:
        if args.verbose:
            print(f"Running extractive summarization with {args.algorithm}...")
        
        try:
            extractive_summarizer = ExtractiveSummarizer()
            extractive_result = extractive_summarizer.summarize(
                text,
                method=args.algorithm,
                num_sentences=args.num_sentences
            )
            
            results["summaries"]["extractive"] = extractive_result
            
            if args.verbose:
                print("Extractive summarization completed.")
            
        except Exception as e:
            print(f"Error in extractive summarization: {e}")
            if args.method == "extractive":
                sys.exit(1)
    
    # Abstractive summarization
    if args.method in ["abstractive", "both"]:
        if args.verbose:
            print(f"Loading abstractive model: {args.model}...")
        
        try:
            abstractive_summarizer = AbstractiveSummarizer(args.model)
            
            if args.verbose:
                print("Running abstractive summarization...")
            
            abstractive_result = abstractive_summarizer.summarize(
                text,
                max_length=args.max_length,
                min_length=args.min_length
            )
            
            results["summaries"]["abstractive"] = abstractive_result
            
            if args.verbose:
                print("Abstractive summarization completed.")
            
        except Exception as e:
            print(f"Error in abstractive summarization: {e}")
            if args.method == "abstractive":
                sys.exit(1)
    
    # Text analysis
    if args.analyze:
        if args.verbose:
            print("Running text analysis...")
        
        try:
            analyzer = TextAnalyzer()
            analysis_result = analyzer.analyze_text(text)
            results["analysis"] = analysis_result
            
            if args.verbose:
                print("Text analysis completed.")
            
        except Exception as e:
            print(f"Error in text analysis: {e}")
    
    # Output results
    if args.output:
        try:
            save_summary(results, args.output)
            print(f"Results saved to: {args.output}")
        except Exception as e:
            print(f"Error saving results: {e}")
    
    # Print results to console
    print("\n" + "="*60)
    print("SUMMARIZATION RESULTS")
    print("="*60)
    
    for summary_type, summary_data in results["summaries"].items():
        print(f"\n{summary_type.upper()} SUMMARY:")
        print("-" * 40)
        
        if "error" in summary_data:
            print(f"Error: {summary_data['error']}")
        else:
            print(f"Method/Model: {summary_data.get('method', summary_data.get('model', 'Unknown'))}")
            print(f"Summary: {summary_data['summary']}")
            print(f"Compression: {summary_data['compression_ratio']:.1%}")
    
    if args.analyze and "analysis" in results:
        print(f"\nTEXT ANALYSIS:")
        print("-" * 40)
        
        analysis = results["analysis"]
        
        # Basic stats
        stats = analysis["basic_statistics"]
        print(f"Words: {stats['word_count']}")
        print(f"Sentences: {stats['sentence_count']}")
        print(f"Avg words per sentence: {stats['avg_words_per_sentence']:.1f}")
        
        # Readability
        if "error" not in analysis["readability"]:
            readability = analysis["readability"]
            print(f"Flesch Reading Ease: {readability['flesch_reading_ease']:.1f}")
            print(f"Flesch-Kincaid Grade: {readability['flesch_kincaid_grade']:.1f}")
        
        # Top keywords
        keywords = analysis["keywords"][:5]
        print(f"Top keywords: {', '.join([kw[0] for kw in keywords])}")
        
        # Sentiment
        sentiment = analysis["sentiment"]
        print(f"Sentiment: {sentiment['sentiment']} (polarity: {sentiment['polarity']:.3f})")


if __name__ == "__main__":
    main()