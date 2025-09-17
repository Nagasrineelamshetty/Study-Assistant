"""
summarizer.py
Summarize text chunks using Hugging Face transformers.
"""

from typing import List, Union
from transformers import pipeline

# Load once at module import (saves time)
# You can swap model to "sshleifer/distilbart-cnn-12-6" for faster inference
summarizer_pipeline = pipeline(
    "summarization",
    model="facebook/bart-large-cnn"  # big but good quality
)

def summarize_text(
    text: Union[str, List[str]],
    max_length: int = 130,
    min_length: int = 30,
    do_sample: bool = False
) -> Union[str, List[str]]:
    """
    Summarize a string or list of strings.
    Args:
        text: single string or list of strings
        max_length: max tokens in summary
        min_length: min tokens in summary
        do_sample: random sampling (for creative summaries)
    Returns:
        Summarized text(s).
    """
    if isinstance(text, str):
        # Single string
        summary = summarizer_pipeline(
            text,
            max_length=max_length,
            min_length=min_length,
            do_sample=do_sample
        )[0]['summary_text']
        return summary

    elif isinstance(text, list):
        # List of strings
        results = summarizer_pipeline(
            text,
            max_length=max_length,
            min_length=min_length,
            do_sample=do_sample
        )
        return [r['summary_text'] for r in results]
    else:
        raise ValueError("text must be a string or a list of strings")


if __name__ == "__main__":
    # Quick test
    sample_text = (
        "Students and professionals often struggle to process and integrate "
        "learning materials spread across multiple formats such as textbooks, diagrams, and recorded lectures. "
        "Existing tools typically handle only one modality at a time, leaving users to manually combine insights."
    )
    print("Original:", sample_text)
    print("Summary:", summarize_text(sample_text))
