
from transformers import pipeline

class FlanT5Summarizer:

    def __init__(self):
        self.summarizer = pipeline(
            "summarization",
            model="google/flan-t5-base",
            device=0
        )

    def summarize(self, text):
        summary = self.summarizer(
            text,
            max_length=80,
            min_length=25,
            do_sample=False
        )
        return summary[0]["summary_text"]
