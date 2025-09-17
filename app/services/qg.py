"""
qg.py
Generate quiz-style questions from text using Hugging Face transformers.
"""

from typing import List
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Load model once
MODEL_NAME = "valhalla/t5-base-qg-hl"  # T5 fine-tuned for question generation
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

def generate_questions(context: str, answers: List[str], max_length: int = 64) -> List[str]:
    """
    Generates questions given a context and a list of answers.
    We wrap answers in <hl> tags for the model.
    Args:
        context: The full passage of text.
        answers: A list of strings to generate questions for.
        max_length: Max token length of generated question.
    Returns:
        List of generated questions.
    """
    questions = []
    for ans in answers:
        # Wrap the answer in <hl> tags as expected by the model
        highlighted_context = context.replace(ans, f"<hl> {ans} <hl>")
        input_text = f"generate question: {highlighted_context}"
        inputs = tokenizer.encode(input_text, return_tensors="pt")
        outputs = model.generate(inputs, max_length=max_length, num_beams=4)
        question = tokenizer.decode(outputs[0], skip_special_tokens=True)
        questions.append(question)
    return questions

if __name__ == "__main__":
    # Quick test
    passage = (
        "Multimodal Study Assistant uses Hugging Face transformers for text, "
        "CLIP for image-text understanding, and Whisper for speech transcription."
    )
    answers = ["Hugging Face transformers", "CLIP", "Whisper"]
    qs = generate_questions(passage, answers)
    print("Generated questions:")
    for q in qs:
        print("-", q)
