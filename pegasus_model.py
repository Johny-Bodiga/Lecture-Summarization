
from transformers import pipeline

class PegasusSummarizer:

    def __init__(self):
        self.summarizer = pipeline(
            "summarization",
            model="google/pegasus-xsum",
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
