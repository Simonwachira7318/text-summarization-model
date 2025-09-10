"""
Utility functions for the text summarization project.
"""

import os
import re
from typing import Dict, List, Optional
import json


def read_text_file(file_path: str) -> str:
    """
    Read text from a file with encoding detection.
    
    Args:
        file_path (str): Path to the text file
        
    Returns:
        str: Content of the file
    """
    encodings = ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1']
    
    for encoding in encodings:
        try:
            with open(file_path, 'r', encoding=encoding) as file:
                return file.read()
        except UnicodeDecodeError:
            continue
        except FileNotFoundError:
            raise FileNotFoundError(f"File not found: {file_path}")
    
    raise ValueError(f"Could not decode file {file_path} with any of the attempted encodings")


def clean_text(text: str) -> str:
    """
    Clean and normalize text for processing.
    
    Args:
        text (str): Raw text to clean
        
    Returns:
        str: Cleaned text
    """
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Remove special characters but keep punctuation
    text = re.sub(r'[^\w\s\.\,\!\?\;\:\-\(\)\[\]\{\}\"\']+', '', text)
    
    # Fix common encoding issues
    text = text.replace('"', '"').replace('"', '"')
    text = text.replace(''', "'").replace(''', "'")
    text = text.replace('–', '-').replace('—', '-')
    
    return text.strip()


def save_summary(summary_data: Dict, output_path: str):
    """
    Save summary results to a JSON file.
    
    Args:
        summary_data (Dict): Summary data to save
        output_path (str): Path to save the summary
    """
    with open(output_path, 'w', encoding='utf-8') as file:
        json.dump(summary_data, file, indent=2, ensure_ascii=False)


def load_sample_texts() -> Dict[str, str]:
    """
    Load sample texts for demonstration.
    
    Returns:
        Dict[str, str]: Dictionary of sample texts
    """
    return {
        "technology": """
        Artificial Intelligence (AI) has emerged as one of the most transformative technologies of the 21st century, 
        revolutionizing industries and reshaping the way we live and work. From machine learning algorithms that power 
        recommendation systems to natural language processing models that enable human-computer interaction, AI has 
        become an integral part of our daily lives. The rapid advancement in computational power, coupled with the 
        availability of vast amounts of data, has accelerated the development of sophisticated AI systems capable of 
        performing complex tasks that were once thought to be exclusively human domains.
        
        Machine learning, a subset of AI, has shown remarkable progress in recent years. Deep learning models, inspired 
        by the structure and function of the human brain, have achieved breakthrough results in image recognition, 
        speech processing, and language understanding. These neural networks, with their ability to learn patterns 
        from data, have enabled applications ranging from autonomous vehicles to medical diagnosis systems. The 
        transformer architecture, introduced in 2017, has particularly revolutionized natural language processing, 
        leading to the development of large language models like GPT and BERT that can generate human-like text and 
        understand context with unprecedented accuracy.
        
        However, the rapid advancement of AI also brings challenges and ethical considerations. Issues such as 
        algorithmic bias, privacy concerns, job displacement, and the need for transparency in AI decision-making 
        have become increasingly important. As AI systems become more powerful and ubiquitous, ensuring their 
        responsible development and deployment is crucial for maintaining public trust and maximizing their 
        benefits for society.
        """,
        
        "climate": """
        Climate change represents one of the most pressing challenges facing humanity in the 21st century. The 
        overwhelming scientific consensus indicates that human activities, particularly the emission of greenhouse 
        gases from burning fossil fuels, are the primary drivers of the current warming trend. Since the Industrial 
        Revolution, atmospheric concentrations of carbon dioxide have increased by over 40%, leading to a global 
        average temperature rise of approximately 1.1 degrees Celsius above pre-industrial levels.
        
        The impacts of climate change are already visible across the globe. Rising sea levels threaten coastal 
        communities, while more frequent and intense extreme weather events, including hurricanes, droughts, and 
        heatwaves, cause widespread damage to infrastructure and ecosystems. Arctic ice is melting at an alarming 
        rate, contributing to sea-level rise and disrupting global weather patterns. Changes in precipitation 
        patterns affect agriculture and water resources, potentially leading to food and water security issues 
        in vulnerable regions.
        
        Addressing climate change requires unprecedented global cooperation and rapid transformation of energy 
        systems, transportation, and industrial processes. The transition to renewable energy sources such as 
        solar, wind, and hydroelectric power is accelerating, driven by technological improvements and decreasing 
        costs. However, achieving the goals set by the Paris Agreement to limit global warming to well below 2 
        degrees Celsius requires immediate and sustained action from governments, businesses, and individuals 
        worldwide. This includes not only reducing emissions but also developing adaptation strategies to cope 
        with the unavoidable impacts of climate change that are already locked in due to past emissions.
        """,
        
        "space": """
        Space exploration has entered a new era of unprecedented activity and innovation, driven by both government 
        agencies and private companies. The 21st century has witnessed remarkable achievements in our understanding 
        of the cosmos and our ability to explore beyond Earth's atmosphere. NASA's Mars rovers have provided 
        detailed insights into the Red Planet's geology and potential for past life, while the James Webb Space 
        Telescope has revolutionized our view of the early universe with its infrared observations of distant 
        galaxies and exoplanets.
        
        The emergence of commercial spaceflight has dramatically changed the landscape of space exploration. 
        Companies like SpaceX, Blue Origin, and Virgin Galactic have developed reusable rocket technology, 
        significantly reducing the cost of launching payloads into orbit. SpaceX's Falcon Heavy and Starship 
        programs aim to make space travel more accessible and eventually enable human missions to Mars. The 
        International Space Station continues to serve as a crucial platform for scientific research and 
        international cooperation, while plans for lunar bases and Mars colonies are becoming increasingly 
        concrete.
        
        The search for extraterrestrial life remains one of the most compelling aspects of space exploration. 
        The discovery of potentially habitable exoplanets in the "Goldilocks zone" of their stars has fueled 
        speculation about the possibility of life beyond Earth. Missions to Jupiter's moon Europa and Saturn's 
        moon Enceladus are planned to investigate their subsurface oceans, which may harbor conditions suitable 
        for life. As technology continues to advance, the dream of becoming a multi-planetary species is 
        gradually transforming from science fiction into a realistic possibility.
        """
    }


def calculate_rouge_scores(reference: str, summary: str) -> Dict[str, float]:
    """
    Calculate simple ROUGE-like scores for summary evaluation.
    
    Args:
        reference (str): Reference text
        summary (str): Generated summary
        
    Returns:
        Dict[str, float]: Dictionary containing ROUGE-like scores
    """
    def get_ngrams(text: str, n: int) -> set:
        words = text.lower().split()
        return set(tuple(words[i:i+n]) for i in range(len(words)-n+1))
    
    def calculate_f1(precision: float, recall: float) -> float:
        if precision + recall == 0:
            return 0.0
        return 2 * precision * recall / (precision + recall)
    
    # ROUGE-1 (unigrams)
    ref_unigrams = get_ngrams(reference, 1)
    sum_unigrams = get_ngrams(summary, 1)
    
    if len(sum_unigrams) == 0:
        rouge1_precision = 0.0
    else:
        rouge1_precision = len(ref_unigrams & sum_unigrams) / len(sum_unigrams)
    
    if len(ref_unigrams) == 0:
        rouge1_recall = 0.0
    else:
        rouge1_recall = len(ref_unigrams & sum_unigrams) / len(ref_unigrams)
    
    rouge1_f1 = calculate_f1(rouge1_precision, rouge1_recall)
    
    # ROUGE-2 (bigrams)
    ref_bigrams = get_ngrams(reference, 2)
    sum_bigrams = get_ngrams(summary, 2)
    
    if len(sum_bigrams) == 0:
        rouge2_precision = 0.0
    else:
        rouge2_precision = len(ref_bigrams & sum_bigrams) / len(sum_bigrams)
    
    if len(ref_bigrams) == 0:
        rouge2_recall = 0.0
    else:
        rouge2_recall = len(ref_bigrams & sum_bigrams) / len(ref_bigrams)
    
    rouge2_f1 = calculate_f1(rouge2_precision, rouge2_recall)
    
    return {
        "rouge1_precision": round(rouge1_precision, 4),
        "rouge1_recall": round(rouge1_recall, 4),
        "rouge1_f1": round(rouge1_f1, 4),
        "rouge2_precision": round(rouge2_precision, 4),
        "rouge2_recall": round(rouge2_recall, 4),
        "rouge2_f1": round(rouge2_f1, 4)
    }


def format_summary_output(summary_data: Dict) -> str:
    """
    Format summary data for display.
    
    Args:
        summary_data (Dict): Summary data to format
        
    Returns:
        str: Formatted summary output
    """
    output = []
    output.append("=" * 50)
    output.append("TEXT SUMMARIZATION RESULTS")
    output.append("=" * 50)
    
    if "error" in summary_data:
        output.append(f"Error: {summary_data['error']}")
        return "\n".join(output)
    
    output.append(f"Method: {summary_data.get('method', 'Unknown')}")
    output.append(f"Model: {summary_data.get('model', 'N/A')}")
    output.append("")
    
    output.append("SUMMARY:")
    output.append("-" * 20)
    output.append(summary_data.get('summary', ''))
    output.append("")
    
    output.append("STATISTICS:")
    output.append("-" * 20)
    output.append(f"Original length: {summary_data.get('original_length', 0)} words")
    output.append(f"Summary length: {summary_data.get('summary_length', 0)} words")
    output.append(f"Compression ratio: {summary_data.get('compression_ratio', 0):.2%}")
    
    if 'chunks_processed' in summary_data:
        output.append(f"Chunks processed: {summary_data['chunks_processed']}")
    
    return "\n".join(output)